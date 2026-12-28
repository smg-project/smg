//! The admission step of an admission that holds requests, for a host's own process and for the
//! asks a controller decides ([`Asker`]).

use std::{
    cell::Cell,
    marker::PhantomData,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    admitted, binding_labels,
    document::InForce,
    made::{first_ask, unjudged, Made},
    overlap, put_out,
    request::{would_refuse_into, Ticket},
    single,
    tickets::{self, found::keep_charged, Asked, Tickets},
    with_shadow::Beside,
    Loaded, PoolMembers,
};
use crate::{
    engine::{
        decision::{
            Decision, LimitAmount, Overlap, Pick, Queue, Share, Shed, ShedReason, Trace, ADMISSION,
            ADMISSION_CLOSED,
        },
        decision_engine::{DecideOutcome, Request, RequestMaker},
        framework::{
            admission::{
                booked::Key, put_out::Carried, Admitted, Judged, LoadLimits, Part, DECODES,
                ENCODERS, FIRST,
            },
            limits::Charged,
        },
        lease_events,
        records::DecisionClock,
        view::{Constraints, Phase, RequestFacts},
    },
    store::GatewayId,
    tracking::lease::{Lease, LeaseId, Side},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Asker {
    pub(crate) ticket: Option<u64>,
    /// A controller states none: its file keeps each ticket's own deadline.
    pub(crate) wait_left: Option<Duration>,
    pub(crate) minted_under: u64,
    pub(crate) holds: bool,
    pub(crate) gateway: GatewayId,
    /// Zero where the ask states none.
    pub(crate) body_tokens: u32,
}

impl Asker {
    pub(crate) fn own(carried: Option<Ticket>) -> Self {
        Self {
            ticket: carried.map(|ticket| ticket.id),
            wait_left: carried.map(|ticket| Duration::from_micros(ticket.max_wait_micros.into())),
            minted_under: LeaseId::OWN,
            holds: true,
            gateway: GatewayId::LOCAL,
            body_tokens: 0,
        }
    }
}

pub(super) struct NoAsker;

impl From<NoAsker> for Option<&Asker> {
    fn from(_: NoAsker) -> Self {
        None
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "matched where it is returned; a boxed answer would allocate at each held request"
)]
pub(super) enum Step<'m> {
    Go,
    Booked(Booking<'m>),
    Answer(Decision),
}

const TURN: u8 = 1;
const AGED: u8 = 2;
const PAID: u8 = 4;

pub(super) struct Booking<'m> {
    load_limits: &'m Arc<LoadLimits>,
    part: Part,
    pools: u8,
    /// The order's model while this booking holds a turn on `pools`.
    turn: Option<Arc<str>>,
    /// Bit flags: `TURN` (booked turn), `AGED` (starved headroom), `PAID` (owns top `TAKEN` entry).
    flags: u8,
    _not_send: PhantomData<*const ()>,
}

impl Booking<'_> {
    #[inline(always)]
    pub(super) fn loaded<'e, 'd>(&self, own: Loaded<'e, 'd>) -> Loaded<'e, 'd> {
        if self.flags & AGED != 0 {
            own.with_reserved(self.load_limits.number())
        } else {
            own
        }
    }

    #[cold]
    #[inline(never)]
    fn drop_turn(&mut self) {
        self.finish_paid(true);
        if self.turn.take().is_none() {
            return;
        }
        let held = self.load_limits.begin_unbook_hold();
        self.load_limits.unbook(self.pools);
        if held {
            self.load_limits.mark_unobservable_stale();
            self.load_limits.end_unbook_hold();
        }
    }
}

impl Drop for Booking<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        if self.flags != 0 {
            self.drop_turn();
        }
    }
}

/// On unwind during post-unbook refresh, marks unobservable capacity stale before releasing the
/// latch hold.
struct UnbookHoldGuard<'a> {
    load_limits: &'a LoadLimits,
    held: bool,
}

impl UnbookHoldGuard<'_> {
    fn finish(mut self) -> bool {
        if self.held {
            self.held = false;
            return self.load_limits.end_unbook_hold_quiet();
        }
        false
    }
}

impl Drop for UnbookHoldGuard<'_> {
    fn drop(&mut self) {
        if self.held {
            self.load_limits.mark_unobservable_stale();
            self.load_limits.end_unbook_hold();
        }
    }
}

struct RollbackBooking<'a> {
    admitted: &'a Admitted,
    clock: &'a DecisionClock,
    key: Key,
    pools: u8,
    charged_stored: bool,
    charged_unrecorded: Option<Charged>,
    armed: bool,
}

impl Drop for RollbackBooking<'_> {
    fn drop(&mut self) {
        if self.armed {
            if self.pools != 0 {
                self.admitted.rollback_unbook(self.key, self.pools);
            }
            if self.charged_stored {
                self.admitted
                    .give_up_key(self.key, || self.clock.micros(Instant::now()));
            } else if let Some(charged) = self.charged_unrecorded.take() {
                self.admitted
                    .untrued(charged, || self.clock.micros(Instant::now()));
            }
        }
    }
}

impl Booking<'_> {
    /// Return the turn before waking the next ticket.
    #[inline(always)]
    fn end(self, own: Loaded<'_, '_>) {
        if self.flags != 0 {
            return self.end_turn(own);
        }
        if self.load_limits.reads_in_flight() {
            own.wake_owed(own.document);
        }
    }

    fn finish_paid(&mut self, restore: bool) {
        if self.flags & PAID != 0 {
            tickets::pop_taken(restore);
        }
        self.flags = 0;
    }

    #[cold]
    #[inline(never)]
    fn end_turn(mut self, own: Loaded<'_, '_>) {
        (self.flags & PAID != 0)
            .then(|| tickets::untrue_taken(own.document, own.clock.micros(Instant::now())));
        if self.turn.is_none() {
            if self.pools != 0 && self.load_limits.reads_in_flight() {
                own.wake_owed(own.document);
            }
            return self.finish_paid(false);
        }
        let load_limits = self.load_limits;
        let unobservable = load_limits.needs_unobservable_recheck();
        let admitted = unobservable
            .then(|| own.document.spec.engine().admitted())
            .flatten();
        let mut hold = UnbookHoldGuard {
            load_limits,
            held: false,
        };
        if let Some(admitted) = admitted {
            let _ = admitted.recheck_unobservable_in_flight(load_limits);
        }
        hold.held = unobservable && load_limits.begin_unbook_hold();
        let Some(model) = self.turn.take() else {
            return;
        };
        let released = load_limits.unbook_quiet(self.pools);
        if let Some(admitted) = admitted {
            let _ = admitted.recheck_unobservable_in_flight(load_limits);
        }
        let lifted = hold.finish();
        if (released || lifted || load_limits.reads_in_flight()) && load_limits.has_waiters() {
            own.wake_one(own.document, load_limits, &model);
        }
        self.finish_paid(false);
    }

    fn keep(self, own: Loaded<'_, '_>, later: u8, key: Key, decision: &mut Decision) {
        let pools = self.pools;
        let later = if pools == 0 { 0 } else { later };
        // A side its sessions rule keeps from the profile books on to its dispatch, which the
        // admissions' own count takes, whatever `later` says of it.
        let hears = |side, pool| {
            let kept = pools & pool != 0 && !lease_events::stages_hear(decision, side);
            if later & pool != 0 || kept {
                pool
            } else {
                0
            }
        };
        let side = if self.pools & DECODES == 0 {
            Side::Single
        } else {
            Side::Prefill
        };
        let heard = hears(side, FIRST) | hears(Side::Decode, DECODES);
        let to_send = heard & DECODES & !later != 0;
        let admitted = own.document.spec.engine().admitted();
        let mut rollback = None;
        if let (Decision::Pick(pick), Some(admitted)) = (decision, admitted) {
            (self.flags & PAID != 0).then(tickets::clear_taken_cached);
            let picked = pick.targets.first().filter(|_| heard != 0);
            let kept = picked
                .is_some_and(|on| admitted.record(key, self.load_limits, self.part, heard, on));
            if kept {
                if pick.targets.book() {
                    if to_send {
                        admitted.books_to_send(key);
                    }
                    rollback = Some(RollbackBooking {
                        admitted,
                        clock: &own.object.clock,
                        key,
                        pools: heard,
                        charged_stored: false,
                        charged_unrecorded: None,
                        armed: true,
                    });
                } else {
                    // A pick that takes no word tells no end: its record
                    // goes, and its part comes off its workers with it.
                    admitted.unbook(key, heard);
                }
            }
        }
        // A ticket's turn ends here on every pool, behind the part that
        // the pick's workers took: the request is placed, or goes nowhere.
        self.end(own);
        if let Some(mut rollback) = rollback {
            rollback.armed = false;
        }
    }

    fn keep_charged(
        self,
        own: Loaded<'_, '_>,
        later: u8,
        key: Key,
        decision: &mut Decision,
        charged: Charged,
    ) {
        let pools = self.pools;
        let later = if pools == 0 { 0 } else { later };
        let hears = |side, pool| {
            let kept = pools & pool != 0 && !lease_events::stages_hear(decision, side);
            if later & pool != 0 || kept {
                pool
            } else {
                0
            }
        };
        let side = if self.pools & DECODES == 0 {
            Side::Single
        } else {
            Side::Prefill
        };
        let heard = hears(side, FIRST) | hears(Side::Decode, DECODES);
        let to_send = heard & DECODES & !later != 0;
        let admitted = own.document.spec.engine().admitted();
        let mut rollback = None;
        if let (Decision::Pick(pick), Some(admitted)) = (decision, admitted) {
            rollback = Some(RollbackBooking {
                admitted,
                clock: &own.object.clock,
                key,
                pools: 0,
                charged_stored: false,
                charged_unrecorded: charged.any().then_some(charged),
                armed: true,
            });
            if self.flags & PAID != 0 && charged.cached() != 0 {
                tickets::clear_taken_cached();
            }
            let picked = pick.targets.first().copied().filter(|_| heard != 0);
            let Some(on) = picked else {
                if admitted.charged(key, charged) {
                    if let Some(rollback) = rollback.as_mut() {
                        rollback.charged_stored = true;
                        rollback.charged_unrecorded = None;
                    }
                }
                self.end(own);
                if let Some(mut rollback) = rollback {
                    rollback.armed = false;
                }
                return;
            };
            let (booked, stored) =
                admitted.record_charged(key, (self.load_limits, self.part, heard, &on), charged);
            if stored {
                if let Some(rollback) = rollback.as_mut() {
                    rollback.charged_stored = true;
                    rollback.charged_unrecorded = None;
                }
            }
            if booked {
                if pick.targets.book() {
                    if to_send {
                        admitted.books_to_send(key);
                    }
                    if let Some(rollback) = rollback.as_mut() {
                        rollback.pools = heard;
                    }
                } else {
                    admitted.unbook(key, heard);
                }
            }
        }
        // A ticket's turn ends here on every pool, behind the part that
        // the pick's workers took: the request is placed, or goes nowhere.
        self.end(own);
        if let Some(mut rollback) = rollback {
            rollback.armed = false;
        }
    }

    pub(super) fn keep_pair(self, own: Loaded<'_, '_>, later: bool, of: &mut DecideOutcome) {
        let on = if later { FIRST | DECODES } else { FIRST };
        let key = of
            .lease
            .as_ref()
            .map(|leased| Key::Lease(leased.lease.id.0));
        match key {
            Some(key) => self.keep(own, on, key, &mut of.decision),
            None => self.end(own),
        }
    }

    pub(super) fn keep_unfiled(self, own: Loaded<'_, '_>, decision: &mut Decision) {
        let key = Key::Seed(decision.trace().seed);
        self.keep(own, FIRST | DECODES, key, decision);
    }
}

pub(super) fn charged(own: Loaded<'_, '_>, decision: &Decision, key: Key, charged: Charged) {
    if decision.pick().is_none() {
        return;
    }
    if let Some(admitted) = own.document.spec.engine().admitted() {
        admitted.charged(key, charged);
    }
}
/// Call ahead of `charged` or `Booking::keep_charged`, which keeps the word this returns: under
/// the file's lock the turn takes the estimate its ticket still holds, and drops one that a sweep
/// or a hold's drop untrued first. A request that waits again leaves the estimate with its ticket,
/// which may have its next turn by now.
#[inline(always)]
#[must_use]
pub(super) fn finish_turn(
    own: Loaded<'_, '_>,
    decision: &Decision,
    late: Option<&Made<'_, '_>>,
    word: Charged,
    now: Instant,
) -> Charged {
    if word.cached() == 0 {
        return word;
    }
    finish_turn_cached(own, decision, late, word, now)
}

#[cold]
#[inline(never)]
fn finish_turn_cached(
    own: Loaded<'_, '_>,
    decision: &Decision,
    late: Option<&Made<'_, '_>>,
    word: Charged,
    now: Instant,
) -> Charged {
    if matches!(decision, Decision::Queue(_)) {
        return word;
    }
    let Some((made, ticket)) = late.and_then(|made| Some((made, made.ticket()?))) else {
        return word;
    };
    let tickets = &own.tickets;
    let picked = decision.pick().is_some();
    let took = tickets.finish_turn(ticket.id, picked, own.document, now);
    if took || !made.claimed.get() {
        return word;
    }
    word.holding(0)
}

thread_local! {
    static UNFILED: Cell<Charged> = const { Cell::new(Charged::NONE) };
}

/// The cell stands empty at each put; a word left over would be kept under another request's lease
/// at the thread's next filing.
fn leave_unfiled(word: Charged) {
    debug_assert!(
        !UNFILED.get().any(),
        "a word waits unfiled with this thread at a put: {:?}",
        UNFILED.get()
    );
    UNFILED.set(word);
}

/// `word` waits with the thread, not under the seed: a seed is its gateway's to state, so two
/// requests of one seed on two threads would meet under it, and one would take the other's word.
pub(super) fn charged_unfiled(decision: &Decision, word: Charged) {
    let files = |pick: &Pick| pick.targets.first().is_some();
    if decision.pick().is_some_and(files) {
        leave_unfiled(word);
    }
}

/// A controller's filing must take it for each pick under a document that states a limit of tokens,
/// and a faulting frame's thread takes it where it counts the fault.
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "a controller's deciding thread calls it")
)]
pub(crate) fn take_unfiled() -> Charged {
    UNFILED.replace(Charged::NONE)
}

thread_local! {
    static WOULD_REFUSE: Cell<Option<LimitAmount>> = const { Cell::new(None) };
}

#[inline(always)]
pub(super) fn would_refuse_unfiled(amount: LimitAmount) {
    WOULD_REFUSE.with(|kept| would_refuse_into(kept, amount));
}

#[inline(always)]
pub(super) fn would_refuse_begins(asker: Option<&Asker>) {
    debug_assert!(
        asker.is_none() || WOULD_REFUSE.get().is_none(),
        "an amount that a limit lacked waits with this thread at the next charge: {:?}",
        WOULD_REFUSE.get()
    );
}

/// A controller's deciding thread must take it behind each frame's decision, whatever became of
/// that decision.
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "a controller's deciding thread calls it")
)]
pub(crate) fn take_would_refuse() -> Option<LimitAmount> {
    WOULD_REFUSE.take()
}

pub(super) fn keep_pair_charged(
    own: Loaded<'_, '_>,
    booking: Option<Booking<'_>>,
    later: bool,
    of: &mut DecideOutcome,
    word: Charged,
) {
    let Some(key) = of
        .lease
        .as_ref()
        .map(|leased| Key::Lease(leased.lease.id.0))
    else {
        if let Some(booking) = booking {
            booking.end(own);
        }
        return;
    };
    match booking {
        Some(booking) => {
            let on = if later { FIRST | DECODES } else { FIRST };
            booking.keep_charged(own, on, key, &mut of.decision, word);
        }
        None => charged(own, &of.decision, key, word),
    }
    if let Some(admitted) = own.document.spec.engine().admitted().filter(|_| later) {
        admitted.stands_chosen(key);
    }
}

pub(super) struct Unfiled<'m> {
    booking: Option<Booking<'m>>,
    word: Charged,
}

impl<'m> Unfiled<'m> {
    pub(super) fn of(booking: Option<Booking<'m>>, word: Option<Charged>) -> Option<Self> {
        let word = word.unwrap_or(Charged::NONE);
        (booking.is_some() || word.any()).then_some(Self { booking, word })
    }

    #[inline(always)]
    pub(super) fn loaded<'e, 'd>(&self, own: Loaded<'e, 'd>) -> Loaded<'e, 'd> {
        self.booking
            .as_ref()
            .map_or(own, |booking| booking.loaded(own))
    }

    pub(super) fn keep(self, own: Loaded<'_, '_>, decision: &mut Decision) {
        let Self { booking, word } = self;
        if let Some(booking) = booking {
            booking.keep_unfiled(own, decision);
        }
        let files = |pick: &Pick| {
            pick.targets
                .first()
                .is_some_and(|first| first.pair.is_some())
        };
        if word.any() && decision.pick().is_some_and(files) {
            leave_unfiled(word);
        }
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the step reads of a request: its load limits, its pools, its call's request, its host's word of the asker and the load limits' own word"
)]
pub(super) fn step<'m>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    road: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
    keeps: bool,
) -> Step<'m> {
    let left = load_limits
        .sized()
        .then(|| load_limits.left(facts.prompt_size(), 0));
    step_as(own, load_limits, facts, road, late, asker, now, keeps, left)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the step reads of a request: its load limits, its pools, its call's request, its host's word of the asker and the load limits' own two words"
)]
fn step_as<'m>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    road: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
    keeps: bool,
    left: Option<u32>,
) -> Step<'m> {
    debug_assert_eq!(
        keeps,
        load_limits.hold().keeps(),
        "the caller read the load limits' word"
    );
    debug_assert_eq!(
        left.is_some(),
        load_limits.sized(),
        "the caller read the load limits' second word"
    );
    if facts.attempt != 0 || !first_ask(late) {
        return Step::Go;
    }
    // Only an admission that keeps bookings enforces.
    let enforce = keeps && load_limits.hold().enforce;
    let ticket = stated(late, asker, enforce);
    let part = Part {
        uncached: left.unwrap_or(0),
        ..Part::of(facts)
    };
    let booked_on = road & (FIRST | DECODES);
    if ticket.is_none() && load_limits.open() {
        let booked = keeps.then_some((part, booked_on));
        return passed(load_limits, facts, true, booked, None);
    }
    if ticket.is_none() && load_limits.hold().entries.banded() {
        let (booked, fits) = by_band(load_limits, part, booked_on, keeps, facts, late);
        if fits {
            let booked = booked.then_some((part, booked_on));
            return passed(load_limits, facts, true, booked, None);
        }
    }
    if unjudged(late) && load_limits.needs_reports_to_hold() {
        return Step::Go;
    }
    if load_limits.hears_no_report() && unheard(load_limits, late, asker, enforce) {
        return Step::Go;
    }
    if !enforce {
        if load_limits.unstaffed_on(road) {
            return passed(load_limits, facts, true, None, None);
        }
        load_limits.count(facts.priority, Judged::WouldHold);
        return Step::Go;
    }
    if ticket.is_none() && road & ENCODERS != 0 && load_limits.unstaffed_on(ENCODERS) {
        return passed(load_limits, facts, true, None, None);
    }
    filed(own, load_limits, facts, (part, booked_on), late, asker, now)
}

#[cold]
#[inline(never)]
fn by_band(
    load_limits: &LoadLimits,
    part: Part,
    pools: u8,
    keeps: bool,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
) -> (bool, bool) {
    let entries = &load_limits.hold().entries;
    if entries.puts_out() {
        return under_right(load_limits, part, pools, keeps, facts, late);
    }
    let level = entries.lowered_level(facts.priority);
    by_level(load_limits, keeps, level)
}

#[inline(always)]
fn by_level(load_limits: &LoadLimits, keeps: bool, level: usize) -> (bool, bool) {
    let passes = load_limits.open_at(level);
    (passes && keeps, passes)
}

#[cold]
#[inline(never)]
fn under_right(
    load_limits: &LoadLimits,
    part: Part,
    pools: u8,
    keeps: bool,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
) -> (bool, bool) {
    let band = facts.priority;
    let level = load_limits.hold().entries.level_of(band);
    let judged = by_level(load_limits, keeps, level);
    if judged.0 && load_limits.prices_sends() {
        put_out::offer(load_limits, part, pools, band, unheld(facts, late));
    }
    judged
}

fn unheld(facts: &RequestFacts<'_>, late: Option<&Made<'_, '_>>) -> Carried {
    let under = late
        .is_some_and(Made::is_uncharged)
        .then_some(tickets::UNCHARGED);
    let taken = tickets::found::take_charged(facts.seed);
    Carried {
        seed: facts.seed,
        waited: Duration::ZERO,
        held_tokens: facts.held_tokens,
        under: under.or_else(|| taken.map(|(number, _)| number)),
        charged: taken.map_or(Charged::NONE, |(_, word)| word),
    }
}

#[inline(always)]
fn passed<'m>(
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    counted: bool,
    booked: Option<(Part, u8)>,
    turn: Option<Arc<str>>,
) -> Step<'m> {
    if counted {
        load_limits.count(facts.priority, Judged::Passed);
    }
    let Some((part, pools)) = booked else {
        return Step::Go;
    };
    if turn.is_some() {
        load_limits.took_first_turn();
    }
    let booking = Booking {
        load_limits,
        part,
        pools,
        flags: if turn.is_some() { TURN } else { 0 },
        turn,
        _not_send: PhantomData,
    };
    if load_limits.prices_sends() {
        return Step::Booked(booking);
    }
    // A part that weighs on no load limit is no booking: no count of sends would end it.
    Step::Go
}

#[inline(always)]
fn stated(late: Option<&Made<'_, '_>>, asker: Option<&Asker>, enforce: bool) -> Option<u64> {
    match asker {
        Some(asker) => asker.ticket,
        None => late.and_then(Made::ticket).map(|ticket| ticket.id),
    }
    .filter(|_| enforce)
}

/// A ticket already issued still takes its turn.
#[cold]
#[inline(never)]
fn unheard(
    load_limits: &LoadLimits,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    enforce: bool,
) -> bool {
    stated(late, asker, enforce).is_none() && load_limits.needs_reports_to_hold()
}

#[cold]
#[inline(never)]
fn hosts_word(asked: &Asked<'_>) -> bool {
    asked.minted_under == LeaseId::OWN
}

#[inline(always)]
fn hosts_own(asked: &Asked<'_>, stated: u64) -> bool {
    tickets::unanswered(stated) && hosts_word(asked)
}

#[inline(always)]
fn first_answer(asked: &Asked<'_>, stated: Option<u64>, returned: bool) -> bool {
    !returned && !stated.is_some_and(|stated| hosts_own(asked, stated))
}

#[inline(never)]
fn filed<'m>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    (part, booked_on): (Part, u8),
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Step<'m> {
    let remote = asker.is_some();
    // A host's own word of the step, where no controller states one.
    let asker = asker
        .copied()
        .unwrap_or_else(|| Asker::own(late.and_then(Made::ticket)));
    let asked = Asked {
        admission: load_limits.name(),
        model: facts.model,
        band: facts.priority,
        part,
        pools: booked_on,
        seed: facts.seed,
        tenant: facts.tenant.hash,
        ticket: asker.ticket,
        wait_left: asker.wait_left,
        minted_under: asker.minted_under,
        holds: asker.holds,
        gateway: asker.gateway,
        held_tokens: facts.held_tokens,
    };
    let trace = Trace {
        seed: facts.seed,
        generation: own.document.spec.generation(),
        ..Trace::default()
    };
    let refused = |judged, reason, emptied_by, retry_after_secs, returned| {
        if first_answer(&asked, asker.ticket, returned) {
            load_limits.count(facts.priority, judged);
        }
        Step::Answer(Decision::Shed(Shed {
            reason,
            emptied_by,
            retry_after_secs,
            wait_allowed: false,
            amount: None,
            side: None,
            trace,
        }))
    };
    // Under an entry that says an order other than `fifo` the order may
    // choose a ticket at its filing: the ask's own pass, out of line.
    let room = &**load_limits;
    let uncharged = late.is_some_and(Made::is_uncharged);
    let (admitted, extra) = own
        .tickets
        .admit_with_aged(&asked, room, own.document, now, uncharged);
    let (turned, taken_paid) = extra.map_or((None, None), |(t, id, p)| (t, Some((id, p))));
    if let (Some(_), Some(made)) = (&taken_paid, late) {
        made.claimed.set(false);
    }
    let with_paid = |step, taken_paid| match (taken_paid, step) {
        (Some((id, paid)), Step::Booked(mut b)) => {
            tickets::push_taken(Arc::clone(&own.object.tickets), id, paid);
            b.flags |= PAID;
            Step::Booked(b)
        }
        (Some((id, paid)), Step::Go) => {
            tickets::push_taken(Arc::clone(&own.object.tickets), id, paid);
            Step::Booked(Booking {
                load_limits,
                part: Part::default(),
                pools: 0,
                turn: None,
                flags: PAID,
                _not_send: PhantomData,
            })
        }
        (_, step) => step,
    };
    match admitted {
        // A new arrival's pass is counted, whatever ticket it stated but
        // one its host minted itself.
        tickets::Admitted::Arrived {
            booked,
            returned,
            listable,
        } => {
            if booked.is_some() && room.hold().entries.puts_out() {
                let carried = taken_paid.as_ref().map_or_else(
                    || unheld(facts, late),
                    |(_, p)| p.carried(facts.seed, load_limits.name(), now),
                );
                offered(room, listable, (part, booked_on), facts.priority, carried);
            }
            let step = passed(
                load_limits,
                facts,
                first_answer(&asked, asker.ticket, returned),
                booked,
                None,
            );
            with_paid(step, taken_paid)
        }
        tickets::Admitted::Passed { booked } => {
            let (model, aged) = turned.map_or((None, false), |(model, aged)| (Some(model), aged));
            let step = passed(load_limits, facts, asker.ticket.is_none(), booked, model);
            match with_paid(step, taken_paid) {
                Step::Booked(mut b) => {
                    b.flags |= u8::from(aged) * AGED;
                    Step::Booked(b)
                }
                other => other,
            }
        }
        tickets::Admitted::Held {
            id,
            max_wait_micros,
            filed,
        } => {
            // A held request is counted where the file files its ticket: its own ticket that waits on
            // was counted there, and one its host minted itself at that mint. The file files every ask
            // that states no ticket, which a debug build asserts.
            let counted = match asker.ticket {
                None => {
                    debug_assert!(filed, "the file files every ask that states no ticket");
                    true
                }
                Some(stated) => filed && !hosts_own(&asked, stated),
            };
            if counted {
                load_limits.count(facts.priority, Judged::Held);
            }
            if let Some(made) = late {
                made.held_by(own, load_limits.name());
            } else if remote {
                super::refusal::note_asked_scheduler(own, load_limits.name());
            }
            Step::Answer(Decision::Queue(Queue {
                ticket: id,
                max_wait_micros,
                trace,
            }))
        }
        tickets::Admitted::Full {
            retry_after_secs,
            band_alone,
            returned,
        } => {
            let reason = ShedReason::FlowLimit;
            let judged = if band_alone {
                Judged::BandFull
            } else {
                Judged::Full
            };
            if let Some(made) = late {
                made.held_by(own, load_limits.name());
            } else if remote {
                super::refusal::note_asked_scheduler(own, load_limits.name());
            }
            refused(judged, reason, ADMISSION, retry_after_secs, returned)
        }
        tickets::Admitted::Closed {
            retry_after_secs,
            returned,
        } => {
            let reason = ShedReason::PolicyDeclined;
            refused(
                Judged::Closed,
                reason,
                ADMISSION_CLOSED,
                retry_after_secs,
                returned,
            )
        }
    }
}

#[cold]
#[inline(never)]
fn offered(
    load_limits: &LoadLimits,
    listable: bool,
    (part, pools): (Part, u8),
    priority: i32,
    carried: Carried,
) {
    if listable && load_limits.prices_sends() {
        put_out::offer(load_limits, part, pools, priority, carried);
    }
}

/// The decision of a made single request under `load_limits`, those of an admission that keeps a
/// booking ([`admitted::judge`]): its admission step, then behind a pass the decision every request
/// of such a document takes ([`binding_labels::decide`]). The request is decided here so that its
/// booking is kept behind its pick ([`Booking::keep`]) or ended where the decision placed it
/// nowhere. `asker` is what a controller says beside the ask; with none the request is a host's
/// own, and its ticket is the one its placing call carries ([`Asker::own`]).
///
/// Load limits that read the tokens left to prefill size the request by the estimate its
/// decision's naming makes, so it takes its step inside that decision ([`single_sized`]), under
/// either kind of admission. Cold: a request no admission holds runs none of it.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, its load limits, its host's word of the step and the word its shadow said"
)]
pub(super) fn single<'a>(
    own: Loaded<'_, '_>,
    load_limits: &Arc<LoadLimits>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    if load_limits.sized() {
        let load_limits = Some(load_limits);
        return single_sized(
            own,
            load_limits,
            None,
            request,
            members,
            maker,
            late,
            asker,
            loads,
            now,
            said,
        );
    }
    let booking = match step(
        own,
        load_limits,
        &request.facts,
        FIRST,
        late,
        asker,
        now,
        true,
    ) {
        Step::Go => None,
        Step::Answer(decision) => return decision,
        Step::Booked(booking) => Some(booking),
    };
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let unstepped = single::Unstepped;
    let mut decision = binding_labels::decide(
        own, request, members, maker, late, loads, now, said, unstepped,
    );
    if let Some(booking) = booking {
        let key = Key::Seed(decision.trace().seed);
        booking.keep(own, FIRST, key, &mut decision);
    }
    decision
}

fn holders_share(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    owed: bool,
) -> Option<Share> {
    let spec = &own.document.spec;
    let reads = owed
        || spec
            .engine()
            .profile_reads_affinity(facts.model, facts.phase);
    reads.then(|| {
        let blocks = facts.blocks(spec.block_size());
        overlap::deepest(facts.feed(), cx.places, blocks).share()
    })
}

#[cold]
#[inline(never)]
fn charge_inside(
    own: Loaded<'_, '_>,
    owed: &admitted::Owed<'_>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    share: Option<Share>,
    word: &Cell<Charged>,
) -> Option<Decision> {
    let cached = share.map_or(0, |share| share.held_of(owed.body_tokens()));
    match admitted::charge_owed(own, owed, facts, late, cached) {
        Ok(charged) => {
            word.set(charged);
            None
        }
        Err(refused) => Some(refused),
    }
}

#[cold]
#[inline(never)]
fn ticket_keeps(own: Loaded<'_, '_>, step: &Step<'_>, word: Charged) {
    if let Step::Answer(Decision::Queue(queue)) = step {
        let cached = word.cached();
        if cached != 0 {
            own.tickets.charged_cached(queue.ticket, cached);
        }
    }
}

struct Owing<'o, 'd> {
    owed: &'o admitted::Owed<'d>,
    word: Cell<Charged>,
}

#[inline(always)]
fn load_limited_step<'m>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
    share: Option<Share>,
) -> Step<'m> {
    let keeps = load_limits.hold().keeps();
    let stated = facts.prompt_size();
    let held = share.map_or(0, |share| share.held_of(stated));
    let left = Some(load_limits.left(stated, held));
    step_as(
        own,
        load_limits,
        facts,
        FIRST,
        late,
        asker,
        now,
        keeps,
        left,
    )
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the step of a made single request reads: its load limits, the charge it owes with the word of that charge, its host's word of the step and what its decision named"
)]
fn owing_step<'m>(
    own: Loaded<'_, '_>,
    load_limits: Option<&'m Arc<LoadLimits>>,
    owing: &Owing<'_, '_>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
    share: Option<Share>,
) -> Step<'m> {
    if let Some(refused) = charge_inside(own, owing.owed, facts, late, share, &owing.word) {
        return Step::Answer(refused);
    }
    let Some(load_limits) = load_limits else {
        return Step::Go;
    };
    let keeps = load_limits.hold().keeps();
    let left = load_limits.sized().then(|| {
        let stated = facts.prompt_size();
        load_limits.left(stated, share.map_or(0, |share| share.held_of(stated)))
    });
    let _c = keep_charged(own, facts.seed, owing.word.get());
    let step = step_as(
        own,
        load_limits,
        facts,
        FIRST,
        late,
        asker,
        now,
        keeps,
        left,
    );
    ticket_keeps(own, &step, owing.word.get());
    step
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, its load limits, the charge it owes, its host's word of the step and the word its shadow said"
)]
fn single_sized<'a>(
    own: Loaded<'_, '_>,
    load_limits: Option<&Arc<LoadLimits>>,
    owing: Option<&Owing<'_, '_>>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    if request.facts.attempt != 0 || !first_ask(late) {
        let unstepped = single::Unstepped;
        return binding_labels::decide(
            own, request, members, maker, late, loads, now, said, unstepped,
        );
    }
    let own = if let Some(load_limits) = load_limits.filter(|_| owing.is_none()) {
        match prepare_ticket(own, load_limits, &request.facts, FIRST, late, asker, now) {
            Ok(own) => own,
            Err(answer) => return answer,
        }
    } else {
        own
    };
    let mut taken = None;
    let stepped = single::SteppedBy(|facts: &RequestFacts<'_>, cx: &Constraints<'_>| {
        once(&mut taken, || {
            let share = holders_share(own, facts, cx, owing.is_some());
            match (owing, load_limits) {
                (None, Some(load_limits)) => {
                    load_limited_step(own, load_limits, facts, late, asker, now, share)
                }
                (None, None) => Step::Go,
                (Some(owing), load_limits) => {
                    owing_step(own, load_limits, owing, facts, late, asker, now, share)
                }
            }
        })
    });
    let mut decision = binding_labels::decide(
        own, request, members, maker, late, loads, now, said, stepped,
    );
    let facts = &request.facts;
    let unnamed = || match (owing, load_limits) {
        (None, Some(load_limits)) => {
            load_limited_step(own, load_limits, facts, late, asker, now, None)
        }
        (None, None) => Step::Go,
        (Some(owing), load_limits) => {
            owing_step(own, load_limits, owing, facts, late, asker, now, None)
        }
    };
    let step = taken.unwrap_or_else(unnamed);
    if let Some(owing) = owing {
        return charged_behind(own, step, decision, owing.word.get(), said);
    }
    match step {
        Step::Answer(answer) => answer,
        Step::Booked(booking) => {
            let key = Key::Seed(decision.trace().seed);
            booking.keep(own, FIRST, key, &mut decision);
            decision
        }
        Step::Go => decision,
    }
}

#[cold]
#[inline(never)]
fn charged_behind(
    own: Loaded<'_, '_>,
    step: Step<'_>,
    mut decision: Decision,
    word: Charged,
    said: &mut Option<Beside>,
) -> Decision {
    let decision = match step {
        Step::Answer(answer) => answer,
        Step::Booked(booking) => {
            let key = Key::Seed(decision.trace().seed);
            booking.keep_charged(own, FIRST, key, &mut decision, word);
            decision
        }
        Step::Go => {
            let key = Key::Seed(decision.trace().seed);
            charged(own, &decision, key, word);
            decision
        }
    };
    if word.any() {
        Beside::keep(said);
    }
    decision
}

pub(super) fn once<'m>(
    taken: &mut Option<Step<'m>>,
    take: impl FnOnce() -> Step<'m>,
) -> Option<Decision> {
    match taken.get_or_insert_with(take) {
        Step::Answer(answer) => Some(*answer),
        Step::Go | Step::Booked(_) => None,
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, its load limits, its host's word of the step, the word its shadow said and the word of its charge"
)]
pub(super) fn single_charged<'a>(
    own: Loaded<'_, '_>,
    load_limits: &Arc<LoadLimits>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    word: Charged,
) -> Decision {
    struct UntrueOnUnwind<'e, 'd> {
        tickets: &'e Tickets,
        document: &'d InForce,
        clock: &'e DecisionClock,
        ticket: Option<u64>,
        word: Option<Charged>,
    }
    impl Drop for UntrueOnUnwind<'_, '_> {
        fn drop(&mut self) {
            if let Some(word) = self.word.take() {
                // Clear the ticket's stored cached estimate before `untrued`, so a resubmission of
                // the same ticket cannot apply the same correction a second time.
                let should_untrue = match self.ticket {
                    Some(id) => self.tickets.take_charged_cached(id).is_some_and(|c| c != 0),
                    None => true,
                };
                if should_untrue {
                    if let Some(admitted) = self.document.spec.engine().admitted() {
                        admitted.untrued(word, || self.clock.micros(Instant::now()));
                    }
                }
            }
        }
    }
    let mut untrue_guard = UntrueOnUnwind {
        tickets: &own.object.tickets,
        document: own.document,
        clock: &own.object.clock,
        ticket: late.and_then(Made::ticket).map(|ticket| ticket.id),
        word: (word.cached() != 0).then_some(word),
    };
    if load_limits.sized() {
        let load_limits = Some(load_limits);
        let decision = single_sized(
            own,
            load_limits,
            None,
            request,
            members,
            maker,
            late,
            asker,
            loads,
            now,
            said,
        );
        let word = finish_turn(own, &decision, late, word, now);
        charged(own, &decision, Key::Seed(decision.trace().seed), word);
        untrue_guard.word = None;
        return decision;
    }
    let booking = match step(
        own,
        load_limits,
        &request.facts,
        FIRST,
        late,
        asker,
        now,
        true,
    ) {
        Step::Go => None,
        Step::Answer(decision) => {
            untrue_guard.word = None;
            return decision;
        }
        Step::Booked(booking) => Some(booking),
    };
    let own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let unstepped = single::Unstepped;
    let mut decision = binding_labels::decide(
        own, request, members, maker, late, loads, now, said, unstepped,
    );
    let key = Key::Seed(decision.trace().seed);
    let word = finish_turn(own, &decision, late, word, now);
    match booking {
        Some(booking) => {
            untrue_guard.word = None;
            booking.keep_charged(own, FIRST, key, &mut decision, word);
        }
        None => {
            charged(own, &decision, key, word);
            untrue_guard.word = None;
        }
    }
    decision
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the decision of a made single request takes, the charge it owes and the word its shadow said"
)]
pub(super) fn single_estimated<'a>(
    own: Loaded<'_, '_>,
    owed: &admitted::Owed<'_>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
) -> Decision {
    let load_limits = own.holding_limits(&request.facts, (&[members], None), loads, now);
    let owing = Owing {
        owed,
        word: Cell::new(Charged::NONE),
    };
    let owing = Some(&owing);
    single_sized(
        own,
        load_limits,
        owing,
        request,
        members,
        maker,
        late,
        None,
        loads,
        now,
        said,
    )
}

pub(super) fn pair<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    sides: [&'m PoolMembers; 2],
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Step<'m> {
    match own.holding_limits(facts, (&sides, None), loads, now) {
        Some(load_limits) if load_limits.hold().keeps() => step(
            own,
            load_limits,
            facts,
            FIRST | DECODES,
            late,
            asker,
            now,
            true,
        ),
        _ => Step::Go,
    }
}

#[inline]
pub(super) fn pair_inside<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    sides: admitted::Pools<'m, '_>,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    if !own.document.sizes || facts.attempt != 0 || !first_ask(late) {
        return None;
    }
    pair_reads_holders(own, facts, sides, loads, now)
}

#[cold]
#[inline(never)]
fn pair_reads_holders<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    sides: admitted::Pools<'m, '_>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    let engine = own.document.spec.engine();
    let reads = engine.needs_for_phase(Phase::Prefill).affinity
        && engine.reads_holders_at_prefill(facts.model);
    if !reads {
        return None;
    }
    own.holding_limits(facts, sides, loads, now)
        .filter(|load_limits| load_limits.sized())
}

/// `prefills` must be filled under the places of the prefill side's constraints.
pub(super) fn pair_estimate(
    own: Loaded<'_, '_>,
    load_limits: &LoadLimits,
    facts: &RequestFacts<'_>,
    prefills: &overlap::Column,
) -> u32 {
    let stated = facts.prompt_size();
    let blocks = facts.blocks(own.document.spec.block_size());
    let share = Overlap::of(prefills.deepest(), true, blocks, false).share();
    load_limits.left(stated, share.held_of(stated))
}

pub(super) const PAIR: u8 = FIRST | DECODES;

#[cold]
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "returns the queue decision directly"
)]
pub(super) fn prepare_ticket<'e, 'd>(
    own: Loaded<'e, 'd>,
    load_limits: &Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    road: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Result<Loaded<'e, 'd>, Decision> {
    let enforce = load_limits.hold().keeps() && load_limits.hold().enforce;
    if facts.attempt != 0
        || !first_ask(late)
        || own.reserved.is_some()
        || (unjudged(late) && load_limits.needs_reports_to_hold())
    {
        return Ok(own);
    }
    let Some(id) = stated(late, asker, enforce) else {
        return Ok(own);
    };
    let who = asker.map_or((GatewayId::LOCAL, LeaseId::OWN), |a| {
        (a.gateway, a.minted_under)
    });
    match own.tickets.inspect_ticket(
        (id, who.0, who.1),
        (load_limits.name(), facts.model, road & PAIR),
        &**load_limits,
        own.document,
        now,
    ) {
        tickets::TicketState::Continue => Ok(own),
        tickets::TicketState::Reserved(room) => Ok(own.with_reserved(room)),
        tickets::TicketState::Held(ticket, max_wait_micros) => {
            if let Some(made) = late {
                made.held_by(own, load_limits.name());
            } else if asker.is_some() {
                super::refusal::note_asked_scheduler(own, load_limits.name());
            }
            let trace = Trace {
                seed: facts.seed,
                generation: own.document.spec.generation(),
                ..Trace::default()
            };
            Err(Decision::Queue(Queue {
                ticket,
                max_wait_micros,
                trace,
            }))
        }
    }
}

pub(super) fn pair_step<'m>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    now: Instant,
    left: u32,
) -> Step<'m> {
    sized_step(own, load_limits, facts, FIRST | DECODES, late, now, left)
}

pub(super) fn sized_step<'m>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    road: u8,
    late: Option<&Made<'_, '_>>,
    now: Instant,
    left: u32,
) -> Step<'m> {
    let keeps = load_limits.hold().keeps();
    step_as(
        own,
        load_limits,
        facts,
        road,
        late,
        None,
        now,
        keeps,
        Some(left),
    )
}

#[cold]
#[inline(never)]
pub(super) fn sized_unleased(
    (mut own, limits, road, now): (Loaded<'_, '_>, &Arc<LoadLimits>, u8, Instant),
    request: &mut Request<'_>,
    (holds, asker, word): (bool, Option<&Asker>, Option<Charged>),
    run: impl FnOnce(
        Loaded<'_, '_>,
        &mut Request<'_>,
        &mut dyn FnMut(&RequestFacts<'_>, &overlap::Column, &Constraints<'_>) -> Option<Decision>,
    ) -> Decision,
) -> Decision {
    let f = &request.facts;
    let (enforces, holds) = (limits.hold().enforce, holds && asker.is_some());
    if enforces && holds {
        match prepare_ticket(own, limits, f, road, None, asker, now) {
            Ok(o) => own = o,
            Err(d) => return d,
        }
    }
    let (keeps, who) = (limits.hold().keeps(), holds.then_some(asker).flatten());
    let mut taken = (enforces && !holds).then_some(Step::Go);
    let take = |f: &RequestFacts<'_>, l| {
        let _c = word.map(|w| keep_charged(own, f.seed, w));
        step_as(own, limits, f, road, None, who, now, keeps, Some(l))
    };
    let mut step_fn = |f: &RequestFacts<'_>, p: &overlap::Column, _: &Constraints<'_>| {
        once(&mut taken, || take(f, pair_estimate(own, limits, f, p)))
    };
    let mut d = run(own, request, &mut step_fn);
    let whole = || take(&request.facts, limits.left(request.facts.prompt_size(), 0));
    let booking = match taken.unwrap_or_else(whole) {
        Step::Answer(answer) => return answer,
        Step::Go => None,
        Step::Booked(booked) => holds.then_some(booked),
    };
    if let Some(unfiled) = Unfiled::of(booking, word) {
        unfiled.keep(own, &mut d);
    }
    d
}

pub(super) fn decode_taken(own: Loaded<'_, '_>, first: &Decision, lease: &Lease) {
    let Some(key) = lease_events::booked(first, lease) else {
        return;
    };
    own.booked_under(lease.generation, |on| on.asked_by_call(key, false));
}

pub(super) fn decode_kept(own: Loaded<'_, '_>, first: &Decision, lease: &Lease) {
    let Some(key) = lease_events::booked(first, lease) else {
        return;
    };
    own.booked_under(lease.generation, |on| on.asked_by_call(key, true));
}

#[cold]
#[inline(never)]
pub(super) fn decode_taken_charged(
    own: Loaded<'_, '_>,
    first: &Decision,
    lease: &Lease,
    kept: bool,
) {
    if kept {
        decode_kept(own, first, lease);
    } else {
        decode_taken(own, first, lease);
    }
    let key = lease_events::key(first, lease);
    if let (Some(key), Some(admitted)) = (key, own.document.spec.engine().admitted()) {
        admitted.asked(key);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/hold/tests.rs"]
mod tests;
