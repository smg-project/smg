//! The admission step of an admission that holds requests, for a host's own process and for the
//! asks a controller decides ([`Asker`]).
//!
//! An arrival reads the latch and takes no turn. With no waiting ticket it passes
//! where each pool has a worker with room beyond the turns out. Otherwise
//! [`Tickets::admit`](super::tickets::Tickets::admit) may pass it, give it a ticket
//! or refuse it. Under `count-only` it never waits.
//!
//! - [`Booking`] ends a ticket's turn after the pick, even on unwind. The picked workers
//!   hold the request's part under its key (a single's seed or a pair's lease) until
//!   each side's send or release. A decision that places nothing keeps no part.
//! - Under a document that states a limit of tokens, what the limits charged a request is kept the
//!   same way behind a pick, under the same key and lock ([`charged`]); the end of the side that
//!   states its tokens takes it and trues the limits up.
//! - For a controller that charge waits with the deciding thread until it files the lease
//!   ([`charged_unfiled`], [`take_unfiled`]): a seed is its gateway's to state, so a word kept
//!   under one could be taken by another request of that seed.
//! - A controller's engine is built at the whole `share`, so its admission keeps a booking under
//!   `enforce` alone.

use std::{
    cell::Cell,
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
    tickets::{self, Asked, Tickets},
    with_shadow::Beside,
    Loaded, PoolMembers,
};
use crate::{
    engine::{
        affinity_feed::Feed,
        decision::{
            Decision, LiftedVeto, LimitAmount, Pick, Queue, Share, Shed, ShedReason, Trace,
            ADMISSION, ADMISSION_CLOSED,
        },
        decision_engine::{DecideOutcome, Request, RequestMaker},
        framework::{
            admission::{
                booked::{Key, Under},
                put_out::Carried,
                Admitted, Judged, LoadLimits, Part, DECODES, ENCODERS, FIRST,
            },
            limits::Charged,
        },
        lease_events,
        records::DecisionClock,
        view::{AffinityFacts, Constraints, Phase, RequestFacts},
    },
    store::GatewayId,
    tracking::lease::{Lease, LeaseId, Side},
};

/// What a request's host says of the admission step beside the request.
/// A host's own process says it by its placing call ([`Self::own`]). A
/// controller says it of each ask of a gateway, at its own entries: a
/// single request's (`decide_without_lease_asked`), a pair's
/// ([`Loaded::decide_without_lease_beside`]), and an encode request's
/// ([`Loaded::decide_encode_without_lease`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Asker {
    /// The number of the ticket the request hands back.
    pub(crate) ticket: Option<u64>,
    /// The wait left to that ticket on its host's clock ([`Asked::wait_left`]). A controller
    /// states none: its file keeps each ticket's own deadline.
    pub(crate) wait_left: Option<Duration>,
    /// The word a new ticket's number is minted under
    /// ([`Asked::minted_under`]).
    pub(crate) minted_under: u64,
    /// Whether the host holds requests ([`Asked::holds`]).
    pub(crate) holds: bool,
    /// The gateway whose request it is ([`Asked::gateway`]).
    pub(crate) gateway: GatewayId,
    /// The request's body in tokens as a controller's ask states it (`DecideRequest.body_tokens`),
    /// what a limit of tokens charges ([`super::admitted::charge`]); zero where the ask states none.
    pub(crate) body_tokens: u32,
}

impl Asker {
    /// A host's own process: the ticket its placing call `carried`, a
    /// number under the host's own word, and a host that holds. A spec
    /// whose admission holds requests is refused for a host that does not
    /// say so, so the step asks no second time. It states no size here:
    /// the limits' step reads a host's own off its placing call
    /// ([`body_tokens`](super::made::body_tokens)). Only a placing call
    /// hands a ticket back: a request its host decides by a maker of its
    /// own carries none, so that host gives up each ticket it is answered.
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

/// No asker: what a host's own process hands a decision in the place of
/// one, and the step then reads that host's own word ([`Asker::own`]). The
/// value has no size: the call that decides a made single request passes
/// no word for it. Handed as an option, the word cost a request whose
/// profile reads a signal 6 instructions, counted with Callgrind.
pub(super) struct NoAsker;

impl From<NoAsker> for Option<&Asker> {
    fn from(_: NoAsker) -> Self {
        None
    }
}

/// What the step says of a request ahead of its decision.
#[expect(
    clippy::large_enum_variant,
    reason = "matched where it is returned; a boxed answer would allocate at each held request"
)]
pub(super) enum Step<'m> {
    /// The request is decided as ever: it is not its call's first
    /// decision, or it passes with no part booked.
    Go,
    /// The request passes, and its part goes on the workers that its
    /// decision picks. At its ticket's turn it holds that turn too.
    Booked(Booking<'m>),
    /// The request is answered here: a ticket, or a refusal.
    Answer(Decision),
}

/// What a request that passes bears ahead of its decision: the part that
/// goes on its picked workers, and its ticket's turn where it took one up
/// ([`LoadLimits::book`]). An arrival takes no turn. The value ends a
/// turn at its drop, on every pool the turn counts on: a decision that
/// unwinds leaves no turn out. Behind the decision the request's part
/// goes on its picked workers under its key, or on none ([`Self::keep`]).
pub(super) struct Booking<'m> {
    load_limits: &'m Arc<LoadLimits>,
    part: Part,
    /// The pools that the part goes on, and that a turn counts on.
    pools: u8,
    /// Whether the request took its ticket's turn up: that turn is out on
    /// `pools` until this value's drop.
    turn: bool,
    /// Whether the ticket's turn booked starved on `load_limits`.
    aged: bool,
    /// Whether `Passed` is owed on `load_limits` unless this booking is cancelled.
    counted: bool,
    priority: i32,
}

impl Booking<'_> {
    #[inline(always)]
    pub(super) fn loaded<'e, 'd>(&self, own: Loaded<'e, 'd>) -> Loaded<'e, 'd> {
        if self.turn && self.aged {
            own.with_reserved(self.load_limits.number())
        } else {
            own
        }
    }

    fn release_turn(&mut self) {
        if self.turn {
            self.turn = false;
            self.load_limits.unbook(self.pools);
        }
    }

    #[cold]
    #[inline(never)]
    fn cancel(mut self, own: Loaded<'_, '_>) {
        self.counted = false;
        self.end(own);
    }

    #[cold]
    #[inline(never)]
    fn closed_overload(&self, facts: &RequestFacts<'_>, pools: u8) -> bool {
        let limits = self.load_limits;
        if !limits.hold().enforce || !limits.holds(facts.priority) || limits.unstaffed() {
            return false;
        }
        let level = if self.aged {
            0
        } else {
            limits.hold().entries.level_of(facts.priority)
        };
        !limits.has_room(
            Under {
                part: self.part,
                level,
            },
            pools,
        )
    }
}

#[inline(always)]
fn all_overloaded(decision: &Decision) -> bool {
    match decision {
        Decision::Pick(pick) => pick.trace.lifted == LiftedVeto::Overload,
        Decision::Shed(shed) => shed.reason == ShedReason::Saturated,
        Decision::Queue(_) => false,
    }
}

impl Drop for Booking<'_> {
    fn drop(&mut self) {
        if self.counted {
            self.counted = false;
            self.load_limits.count(self.priority, Judged::Passed);
        }
        if self.turn {
            self.turn = false;
            let held = self.load_limits.begin_unbook_hold();
            self.load_limits.unbook(self.pools);
            if held {
                self.load_limits.mark_unobservable_stale();
                self.load_limits.end_unbook_hold();
            }
        }
    }
}

/// RAII guard paired with [`LoadLimits::begin_unbook_hold`] so an unwind
/// during post-unbook refresh marks unobservable capacity stale before
/// releasing the latch hold. Pre-unbook panics are handled by [`Booking::drop`],
/// which acquires the hold around `unbook` and marks stale after decrementing
/// `turns_out`.
struct UnbookHoldGuard<'a> {
    load_limits: &'a LoadLimits,
    held: bool,
}

impl UnbookHoldGuard<'_> {
    fn finish(mut self) {
        if self.held {
            self.held = false;
            self.load_limits.end_unbook_hold();
        }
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

/// Rolls back a newly recorded booking and/or token-limit charge if
/// `Booking::keep`, `Booking::keep_charged`, or `Booking::end` unwinds before
/// the decision is handed back to the caller.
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
    fn end(mut self, own: Loaded<'_, '_>) {
        if self.counted {
            self.counted = false;
            self.load_limits.count(self.priority, Judged::Passed);
        }
        let turn = self.turn;
        let load_limits = self.load_limits;
        let reads_in_flight = load_limits.reads_in_flight();
        let unobservable = turn && load_limits.needs_unobservable_recheck();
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
        self.release_turn();
        if let Some(admitted) = admitted {
            let _ = admitted.recheck_unobservable_in_flight(load_limits);
        }
        hold.finish();
        if turn || reads_in_flight {
            own.wake_owed(own.document);
        }
    }

    /// Keeps the booking under `key` behind `decision` on the pools of `later` (whose send a count
    /// takes behind this decision) and on the pool of a side its sessions rule keeps from the profile
    /// ([`lease_events::stages_hear`]); such a kept decode issued with its prefill books on to its own
    /// send. Every other pool ends here, and so does the whole booking where the decision picks no
    /// worker, the pick takes no word (`Targets::book`), or the key keeps a booking already.
    fn keep(self, own: Loaded<'_, '_>, later: u8, key: Key, decision: &mut Decision) {
        // A side its sessions rule keeps from the profile is counted at its dispatch by the
        // admissions' own count (a decode's too, which no issue counted): its pool books on to that
        // dispatch, whatever `later` says of it.
        let pools = self.pools;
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
        // A decode issued with its prefill books on as a kept side alone
        // does: to its own send, past its prefill's end. One that stands
        // chosen (`later`) leaves with its prefill.
        let to_send = heard & DECODES & !later != 0;
        let admitted = own.document.spec.engine().admitted();
        let mut rollback = None;
        if let (Decision::Pick(pick), Some(admitted)) = (decision, admitted) {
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

    /// [`Self::keep`] that also keeps `charged`, what the limits charged the request, under `key`:
    /// where the decision picks a worker, beside the booking under the key's one lock
    /// ([`Admitted::record_charged`](crate::engine::framework::admission::Admitted::record_charged)),
    /// or alone where no pool books on. The pools kept and ended are those of [`Self::keep`]; a
    /// separate fn so a document that states no limit of tokens runs that one unchanged.
    fn keep_charged(
        self,
        own: Loaded<'_, '_>,
        later: u8,
        key: Key,
        decision: &mut Decision,
        charged: Charged,
    ) {
        let pools = self.pools;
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
            let picked = pick.targets.first().copied().filter(|_| heard != 0);
            let Some(on) = picked else {
                // No pool books on: the word stands alone.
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

    /// Behind a pair's first decision and its issue: the booking is kept
    /// under the pair's lease ([`Self::keep`]), or ended where the
    /// decision placed no pair or issued no lease. The prefills' part
    /// books on to the prefill's send. The decodes' part ends here, where
    /// the decode was issued with its prefill: a count of sends took it at
    /// that issue. It books on where the request sends its decode `later`:
    /// that decode stands chosen.
    /// A decode its sessions rule keeps from the profile books on too: no
    /// issue counted it ([`Self::keep`]).
    pub(super) fn keep_pair(self, own: Loaded<'_, '_>, later: bool, of: &mut DecideOutcome) {
        let on = if later { FIRST | DECODES } else { FIRST };
        let key = of
            .lease
            .as_ref()
            .map(|leased| Key::Lease(leased.lease.id.0));
        match key {
            Some(key) => self.keep(own, on, key, &mut of.decision),
            // A ticket's turn ends with nothing kept: the next ticket may
            // take it.
            None => self.end(own),
        }
    }

    /// [`Self::keep_pair`] behind the decision of a pair whose host files
    /// the lease itself, a controller, and behind an encode request's
    /// there, whose lease is its pair's. The booking is kept under the
    /// request's seed, as a single's is, and that host moves it under the
    /// lease it files. Both parts book on: no count of sends holds the
    /// decode ahead of the filing. That host ends the decodes' part behind
    /// the decode's issue, where a count takes it.
    pub(super) fn keep_unfiled(self, own: Loaded<'_, '_>, decision: &mut Decision) {
        let key = Key::Seed(decision.trace().seed);
        self.keep(own, FIRST | DECODES, key, decision);
    }
}

/// Keeps `charged`, what the limits charged a request, under `key` (a single request's seed, a
/// pair's lease) behind its `decision` ([`Admitted::charged`]); the end of the request's lease takes
/// the word and trues the limits up ([`Admitted::settled`]). Nothing is kept for a word of no limit,
/// nor for a decision that picks no worker: a request that is shed or takes a ticket keeps its
/// charge, as no lease tells its end. A key that keeps a word already keeps its own.
///
/// Used for a request that books no part, and under load limits that read the tokens left to
/// prefill, whose road keeps its booking itself ([`single_charged`]); any other request keeps the
/// word with its booking ([`Booking::keep_charged`]).
///
/// [`Admitted::charged`]: crate::engine::framework::admission::Admitted::charged
/// [`Admitted::settled`]: crate::engine::framework::admission::Admitted::settled
pub(super) fn charged(own: Loaded<'_, '_>, decision: &Decision, key: Key, charged: Charged) {
    if decision.pick().is_none() {
        return;
    }
    if let Some(admitted) = own.document.spec.engine().admitted() {
        admitted.charged(key, charged);
    }
}

thread_local! {
    /// What the limits charged the request this thread last decided for a controller, until the
    /// thread files that request's pick ([`take_unfiled`]); the word of no limit where none waits.
    static UNFILED: Cell<Charged> = const { Cell::new(Charged::NONE) };
}

/// Leaves `word` with the calling thread ([`UNFILED`]) for the filing it runs behind its decision.
/// The cell stands empty at each put (a debug build asserts it): the thread's filing took its last
/// word, or the thread took it where it counted a frame's fault ([`take_unfiled`]). A word left
/// over would be kept under another request's lease at the thread's next filing.
fn leave_unfiled(word: Charged) {
    debug_assert!(
        !UNFILED.get().any(),
        "a word waits unfiled with this thread at a put: {:?}",
        UNFILED.get()
    );
    UNFILED.set(word);
}

/// [`charged`] for a single request that a controller decides: `word` is kept under no key and
/// waits with the calling thread, which files the pick's lease in the same turn and takes the word
/// there ([`take_unfiled`]); its host keeps it under the lease's number from then on. It is kept
/// under no seed because a seed is its gateway's to state: two requests of one seed decided on two
/// threads would meet under it between their decisions and filings, and one would take the other's
/// word.
///
/// A decision that picks no worker leaves no word, by the filing's own test (a pick that names a
/// first target), so no word is left where the host files nothing. Leaving the word is the last
/// step of the request's road ([`leave_unfiled`]).
pub(super) fn charged_unfiled(decision: &Decision, word: Charged) {
    let files = |pick: &Pick| pick.targets.first().is_some();
    if decision.pick().is_some_and(files) {
        leave_unfiled(word);
    }
}

/// Takes the word that the calling thread's last decision of a
/// controller's request left with it, a single request's
/// ([`charged_unfiled`]) or a pair's ([`Unfiled::keep`]), once: none waits
/// behind the take. The word of no limit where the decision left none.
///
/// A controller's filing takes it for each pick under a document that
/// states a limit of tokens, whether the store files the pick a lease or
/// refuses it. A frame that faults between its decision and its filing
/// has it taken where its thread counts the fault. So a word never
/// outlasts its own request's frame, and the filing of a pick whose
/// decision left no word finds none.
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "a controller's deciding thread calls it")
)]
pub(crate) fn take_unfiled() -> Charged {
    UNFILED.replace(Charged::NONE)
}

thread_local! {
    /// The amount a `count-only` rate limit had no room for at the request this thread decides for a
    /// controller ([`would_refuse_unfiled`]), until taken ([`take_would_refuse`]); none if none lacked.
    static WOULD_REFUSE: Cell<Option<LimitAmount>> = const { Cell::new(None) };
}

/// Leaves with the calling thread ([`WOULD_REFUSE`]) that a rate limit
/// under `count-only` had no room for `amount` at the request that the
/// thread decides for a controller. The limits' teller says it there for
/// such a request, and for no request of a host's own process
/// ([`admitted::charge`]). The cell keeps the word by the rule of each
/// cell that keeps one ([`would_refuse_into`]).
///
/// The teller calls it with no lock of a limit held, for a request that a
/// limit had no room for. In line there, it calls nothing and allocates
/// nothing: it reads the cell and stores one amount.
#[inline(always)]
pub(super) fn would_refuse_unfiled(amount: LimitAmount) {
    WOULD_REFUSE.with(|kept| would_refuse_into(kept, amount));
}

/// The charge of a request that a controller decides begins, and
/// `asker` is what the controller says of its ask.
///
/// The thread's cell stands empty there ([`WOULD_REFUSE`]): the thread
/// took its last word behind that request's decision
/// ([`take_would_refuse`]). A debug build asserts that. A road that
/// decided such a request and then never took the word would leave it for
/// the thread's next answer, which would state it of another request:
/// such a road fails its cases here. The test stands ahead of the charge
/// and at no put: each limit of one request's admission that lacks puts.
#[inline(always)]
pub(super) fn would_refuse_begins(asker: Option<&Asker>) {
    debug_assert!(
        asker.is_none() || WOULD_REFUSE.get().is_none(),
        "an amount that a limit lacked waits with this thread at the next charge: {:?}",
        WOULD_REFUSE.get()
    );
}

/// Takes the amount that a rate limit under `count-only` had no room for
/// at the request that the calling thread decided last for a controller
/// ([`would_refuse_unfiled`]), once: none waits behind the take. None
/// where no such limit lacked.
///
/// A controller's deciding thread takes it behind each frame's decision,
/// whatever became of that decision. An answer that leaves states it
/// beside its decision, and the word of a frame that is answered `Busy`,
/// or whose decision panicked, ends there. So a word never outlasts its
/// own request's frame.
#[cfg_attr(
    not(any(test, feature = "controller")),
    expect(dead_code, reason = "a controller's deciding thread calls it")
)]
pub(crate) fn take_would_refuse() -> Option<LimitAmount> {
    WOULD_REFUSE.take()
}

/// [`Booking::keep_pair`] under a document that states a limit of tokens: behind a pair's first
/// decision and its issue, `word`, what the limits charged the pair, is kept under the pair's
/// lease, with the pair's `booking` under one lock where it booked a part and alone where it booked
/// none ([`charged`]). Nothing is kept where the decision issued no lease, and a booking ends there.
///
/// A decode that the request sends `later` stands chosen, as nothing was issued for it: the pair's
/// word stands apart until the side goes ([`Admitted::stands_chosen`]), so the prefill's last word
/// ends the charge of a pair whose decode never went, and no other pair's.
///
/// [`Admitted::stands_chosen`]: crate::engine::framework::admission::Admitted::stands_chosen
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
        // A ticket's turn ends with nothing kept: the next ticket may
        // take it.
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

/// What a pair's admission leaves for behind its decision at the entry of a host that files the
/// lease itself, a controller ([`Loaded::decide_without_lease_beside`]): the part the hold booked,
/// and under a document that states a limit of tokens the word of what the limits charged. An
/// encode request's entry there leaves the same under such a document
/// ([`Loaded::decide_encode_without_lease`]): its pick is filed its pair's lease. One value holds
/// both so the entry tests once behind the decision ([`Self::keep`]); a pair with neither has none.
pub(super) struct Unfiled<'m> {
    /// The pair's part on its admission's load limits.
    booking: Option<Booking<'m>>,
    /// What the limits charged the pair: the word of no limit where no
    /// limit of tokens charged it.
    word: Charged,
}

impl<'m> Unfiled<'m> {
    /// What `booking` and `word` leave for behind the pair's decision:
    /// none where the pair booked no part and no limit of tokens charged
    /// it. A pair whose judge keeps no word hands none.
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

    /// Behind the pair's `decision`: the booking is kept under the request's seed, as under any
    /// document ([`Booking::keep_unfiled`]), and the word waits with the calling thread under no key,
    /// as a single request's does ([`charged_unfiled`]). The thread files the lease in the same turn
    /// and takes the word there ([`take_unfiled`]); its host keeps it under the lease's number, says
    /// there that a decode its request sends later stands chosen ([`Admitted::stands_chosen`]), and
    /// the words its file tells of the lease end the charge.
    ///
    /// A decision that picks no pair leaves no word, by the pair's filing's own test (a pick whose
    /// first target names its decode), so no word is left where the host files nothing.
    ///
    /// [`Admitted::stands_chosen`]: crate::engine::framework::admission::Admitted::stands_chosen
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

/// The admission step of the request `facts` state, ahead of its decision, under `load_limits`:
/// those of an admission that holds its band, in either mode. `road` holds the pools of its road,
/// [`ENCODERS`] among them for a request with an item; its part books on [`FIRST`] and [`DECODES`]
/// alone. `late` is the request as the engine's own call made it, naming the ticket it hands back
/// ([`Made::ticket`]); `asker` is what a controller states beside it, none for a host's own
/// ([`Asker::own`]). `keeps` is the caller's read of
/// [`Hold::keeps`](crate::engine::framework::admission::Hold::keeps): an admission that keeps no
/// booking reads the latch and counts the answer without reserving a turn.
/// Load limits that read the tokens left to prefill ([`LoadLimits::sized`]) count this request at
/// its whole prompt ([`LoadLimits::left`]), so its end moves out what its booking moved in; a
/// request sized by its estimate steps through [`single_sized`], [`pair_step`] or [`sized_step`].
///
/// # Invariants
/// - Only a call's first ask is judged: a decision with an attempt above zero, or one that
///   [`first_ask`] says is no first ask, goes on with no ticket, booking or count.
/// - Not counted again: a pass at a ticket's turn (it is the ticket's), a waiting ticket answered
///   again, an answer to a request this replica counted held before a take of the lead dropped
///   its ticket while that ticket's end is owed, and under `enforce` any answer on a ticket its
///   host minted itself ([`first_answer`]).
/// - A host without reports skips holds that all depend on them.
/// - Under `count-only` no ticket is issued or taken back: a request that does not pass is counted
///   `would-hold` and decided unbooked, but passes unbooked where a pool of its road holds no worker.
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

/// The one body of [`step`]. `left` is the caller's read of [`LoadLimits::sized`]: under load
/// limits that read the tokens left to prefill, the request's estimate of them
/// ([`load_limited_step`]) or its whole prompt where it has none ([`step`]); none under any other.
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
    // An admission that keeps no booking is under `count-only`.
    let enforce = keeps && load_limits.hold().enforce;
    // The ticket the request hands back ([`stated`]).
    let ticket = stated(late, asker, enforce);
    let part = Part {
        uncached: left.unwrap_or(0),
        ..Part::of(facts)
    };
    // The pools its part books, of those of its road: no request books on
    // a load limit of the encoders.
    let booked_on = road & (FIRST | DECODES);
    // An arrival leaves the counts alone until the pick names its workers.
    if ticket.is_none() && load_limits.open() {
        let booked = keeps.then_some((part, booked_on));
        return passed(load_limits, facts, true, booked, false);
    }
    if ticket.is_none() && load_limits.hold().entries.banded() {
        // Reserved bands and bands with preemption have their own latch bits.
        let (booked, fits) = under_reserve(load_limits, part, booked_on, keeps, facts);
        if fits {
            let booked = booked.then_some((part, booked_on));
            return passed(load_limits, facts, true, booked, false);
        }
        // Under entries that may put a request out, an arrival that does not fit goes on to the file,
        // which looks for one to put out behind its ticket's filing ([`tickets::Tickets::admit`]) and
        // offers at its pass ([`filed`]). An offer here cost other admissions 18 instructions a caller.
    }
    // A gateway without reports can still hold on an independent count of sends.
    if unjudged(late) && load_limits.needs_reports_to_hold() {
        return Step::Go;
    }
    // So does one that states no ticket, by whichever call, once the load limits know of such a
    // host ([`LoadLimits::hears_no_report`]); the rest of the rule is out of line ([`unheard`]).
    if load_limits.hears_no_report() && unheard(load_limits, late, asker, enforce) {
        return Step::Go;
    }
    if !enforce {
        // No ticket under `count-only`: the count says what the file of tickets would answer, and the
        // request is decided at once. That file passes, with nothing booked, a request at a pool of its
        // own road that holds no worker.
        if load_limits.unstaffed_on(road) {
            return passed(load_limits, facts, true, None, false);
        }
        load_limits.count(facts.priority, Judged::WouldHold);
        return Step::Go;
    }
    // The file of tickets reads no pool of the encoders: a first ask with an item whose encoders'
    // lists hold no worker passes here unbooked, as under `count-only`, and its decision sheds it.
    // One that comes back with a ticket takes its turn's booking at the file.
    if ticket.is_none() && road & ENCODERS != 0 && load_limits.unstaffed_on(ENCODERS) {
        return passed(load_limits, facts, true, None, false);
    }
    filed(own, load_limits, facts, (part, booked_on), late, asker, now)
}

/// Test the latch at the band's own level. Preemption also offers a passing
/// request to the list of possible victims ([`under_right`]).
#[cold]
#[inline(never)]
fn under_reserve(
    load_limits: &LoadLimits,
    part: Part,
    pools: u8,
    keeps: bool,
    facts: &RequestFacts<'_>,
) -> (bool, bool) {
    // The step read reserving room and putting out as one word: the second is judged apart.
    let entries = &load_limits.hold().entries;
    if entries.puts_out() {
        return under_right(load_limits, part, pools, keeps, facts);
    }
    let level = entries.level_under(facts.priority);
    by_level(load_limits, keeps, level)
}

/// The judgment of [`under_reserve`] for a request whose band stands at
/// `level`: that level's word of the latch.
#[inline(always)]
fn by_level(load_limits: &LoadLimits, keeps: bool, level: usize) -> (bool, bool) {
    let passes = load_limits.open_at(level);
    (passes && keeps, passes)
}

/// [`under_reserve`] under entries that may put a placed request out (`can_preempt`): the request
/// is judged by its band's own ceiling at the level the entries' reserves give it, the highest
/// where none reserves. A request whose booked part weighs on a load limit
/// ([`LoadLimits::prices_sends`]) is offered under its own seed to the list of requests an arrival
/// may put out ([`put_out::offer`]); see there for which ones it lists, its own entry's
/// `preemptible` among them.
#[cold]
#[inline(never)]
fn under_right(
    load_limits: &LoadLimits,
    part: Part,
    pools: u8,
    keeps: bool,
    facts: &RequestFacts<'_>,
) -> (bool, bool) {
    let band = facts.priority;
    let level = load_limits.hold().entries.level_of(band);
    let judged = by_level(load_limits, keeps, level);
    if judged.0 && load_limits.prices_sends() {
        put_out::offer(load_limits, part, pools, band, unheld(facts));
    }
    judged
}

/// What the listing of a request that passed with no ticket keeps for a
/// put-back ([`put_out::offer`]): its seed, no wait, the count of held
/// blocks that its call stated, and no ticket's document.
const fn unheld(facts: &RequestFacts<'_>) -> Carried {
    Carried {
        seed: facts.seed,
        waited: Duration::ZERO,
        held_blocks: facts.held_blocks,
        under: None,
    }
}

/// The step's answer to a request that passes: `booked` is the part that
/// goes on its picked workers and the pools it goes on, `counted` says
/// whether the pass is counted, and `turn` whether the request took its
/// ticket's turn up, which is out on those pools. A pass at a ticket's
/// turn is not counted: it is the ticket's.
#[inline(always)]
fn passed<'m>(
    load_limits: &'m Arc<LoadLimits>,
    facts: &RequestFacts<'_>,
    counted: bool,
    booked: Option<(Part, u8)>,
    turn: bool,
) -> Step<'m> {
    let Some((part, pools)) = booked else {
        if counted {
            load_limits.count(facts.priority, Judged::Passed);
        }
        return Step::Go;
    };
    if turn {
        load_limits.took_first_turn();
    }
    if !load_limits.prices_sends() {
        if counted {
            load_limits.count(facts.priority, Judged::Passed);
        }
        if turn {
            load_limits.unbook(pools);
        }
        return Step::Go;
    }
    Step::Booked(Booking {
        load_limits,
        part,
        pools,
        turn,
        aged: false,
        counted,
        priority: facts.priority,
    })
}

/// The ticket a request hands back: a controller's word of it, or the one
/// a host's own placing call carries. An admission under `count-only`
/// issued no ticket, and takes none back: `enforce` says that the
/// admission holds.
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

/// Whether the word the file was handed of a request is its host's own process's: such a host
/// mints under the bit of its own ids, and a controller under its term. Cold: only a request that
/// states a number of the unanswered kind calls it.
#[cold]
#[inline(never)]
fn hosts_word(asked: &Asked<'_>) -> bool {
    asked.minted_under == LeaseId::OWN
}

/// Whether `stated`, the ticket the request of `asked` states, is one its
/// host minted itself, for a first ask its controller gave no answer
/// ([`tickets::unanswered`]). That mint counted the request `held`. The
/// word is a host's own: a controller's ask states no such number
/// ([`hosts_word`]).
#[inline(always)]
fn hosts_own(asked: &Asked<'_>, stated: u64) -> bool {
    tickets::unanswered(stated) && hosts_word(asked)
}

/// Whether an answer to the request of `asked`, which states the ticket `stated`, is its first,
/// which the hold counts. It is not where its host minted that ticket itself ([`hosts_own`]): the
/// file judges and books such a request as a new arrival, and the hold counts none of its answers.
/// A ticket is read under `enforce` alone, so where a later document turns the admission to
/// `count-only` while such a ticket waits, the request is counted by that mode. Nor is it where the
/// replica counted the request held before a take of the lead dropped its ticket, and no later
/// spec has counted that ticket's end since (`returned`).
#[inline(always)]
fn first_answer(asked: &Asked<'_>, stated: Option<u64>, returned: bool) -> bool {
    !returned && !stated.is_some_and(|stated| hosts_own(asked, stated))
}

/// The file handles a returning ticket or an arrival that did not pass the latch.
/// Keep this path out of the inlined step.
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
        // The tenant's fingerprint, 0 for a request that states none: a
        // ticket filed under `tenant-fair` joins that tenant's line.
        tenant: facts.tenant.hash,
        ticket: asker.ticket,
        wait_left: asker.wait_left,
        minted_under: asker.minted_under,
        holds: asker.holds,
        gateway: asker.gateway,
        // The count of the call's one estimate, which a ticket the request
        // takes keeps for the ask at its turn: zero under a document that
        // matches by no estimate, and for a request no placing call made.
        held_blocks: facts.held_blocks,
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
    let (admitted, aged) = own.tickets.admit_with_aged(&asked, room, own.document, now);
    match admitted {
        // A new arrival's pass is counted, whatever ticket it stated but
        // one its host minted itself.
        tickets::Admitted::Arrived {
            booked,
            returned,
            listable,
        } => {
            // Under entries that may put a placed request out, an arrival that passes here with its
            // part booked, having not fit at the step, is offered to the list as one that fits at the
            // step is ([`offered`]).
            if booked.is_some() && room.hold().entries.puts_out() {
                offered(room, listable, (part, booked_on), facts);
            }
            passed(
                load_limits,
                facts,
                first_answer(&asked, asker.ticket, returned),
                booked,
                false,
            )
        }
        // A turn's pass is its ticket's, and so is the pass of an earlier
        // document's request that states one.
        tickets::Admitted::Passed { booked } => {
            match passed(load_limits, facts, asker.ticket.is_none(), booked, true) {
                Step::Booked(mut b) => {
                    b.aged = aged;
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
            // The scheduler's `refusal` block, for the refusal that the
            // wait may end in: a made request's host reads it with the
            // ticket.
            if let Some(made) = late {
                made.held_by(own, load_limits.name());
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
            // One refusal to the client under either cap. The count says
            // which cap refused: the entry's own, or the admission's.
            let reason = ShedReason::FlowLimit;
            let judged = if band_alone {
                Judged::BandFull
            } else {
                Judged::Full
            };
            // The scheduler's `refusal` block answers a full queue.
            if let Some(made) = late {
                made.held_by(own, load_limits.name());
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

/// Offers to the list, under its own seed, an arrival that passed at the file with its part booked
/// under entries that may put a placed request out (`can_preempt`), having not fit at the step, as
/// [`under_right`] offers one that fits there. It offers only one the file calls `listable`
/// ([`tickets::Admitted::Arrived`]) whose part weighs on a load limit
/// ([`LoadLimits::prices_sends`]); a part that weighs on none is no booking ([`passed`]). Cold:
/// only the arrived arm of [`filed`] calls it.
#[cold]
#[inline(never)]
fn offered(
    load_limits: &LoadLimits,
    listable: bool,
    (part, pools): (Part, u8),
    facts: &RequestFacts<'_>,
) {
    if listable && load_limits.prices_sends() {
        put_out::offer(load_limits, part, pools, facts.priority, unheld(facts));
    }
}

/// Re-checks admission when every worker closed between the open gate (or a
/// returning turn) and placement, so an enforced hold never lifts overload onto
/// a worker at its limit.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "retries a single decision after overload closed behind admission"
)]
fn retry_overloaded<'a, 'm>(
    own: Loaded<'_, '_>,
    load_limits: &'m Arc<LoadLimits>,
    mut booking: Booking<'m>,
    request: &mut Request<'a>,
    members: &'a PoolMembers,
    maker: &dyn RequestMaker,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    said: &mut Option<Beside>,
    mut decision: Decision,
) -> (Decision, Option<Booking<'m>>) {
    while all_overloaded(&decision) && booking.closed_overload(&request.facts, FIRST) {
        *said = None;
        let part = booking.part;
        booking.cancel(own);
        match filed(
            own,
            load_limits,
            &request.facts,
            (part, FIRST),
            late,
            asker,
            now,
        ) {
            Step::Go => return (decision, None),
            Step::Answer(answer) => return (answer, None),
            Step::Booked(next) => booking = next,
        }
        let decide_own = booking.loaded(own);
        decision = binding_labels::decide(
            decide_own,
            request,
            members,
            maker,
            late,
            loads,
            now,
            said,
            single::Unstepped,
        );
    }
    (decision, Some(booking))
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
    #[cfg(test)]
    tests::run_after_step();
    let decide_own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let mut decision = binding_labels::decide(
        decide_own,
        request,
        members,
        maker,
        late,
        loads,
        now,
        said,
        single::Unstepped,
    );
    if let Some(booking) = booking {
        let booking = if all_overloaded(&decision) {
            let (next, booking) = retry_overloaded(
                own,
                load_limits,
                booking,
                request,
                members,
                maker,
                late,
                asker,
                loads,
                now,
                said,
                decision,
            );
            decision = next;
            booking
        } else {
            Some(booking)
        };
        if let Some(booking) = booking {
            let key = Key::Seed(decision.trace().seed);
            booking.keep(own, FIRST, key, &mut decision);
        }
    }
    decision
}

/// The share of its prompt that the deepest holder of a request holds among the workers its
/// constraints `cx` allow, ahead of its pick ([`overlap::deepest`]), which [`single_sized`] sizes
/// it by. None where the request's own profile reads no holders: its send then counts whole.
/// `owed` says it owes a charge by this estimate, which only a profile that reads the holders is
/// owed ([`admitted::charge_looking`]), so then the profile is not asked again.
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

/// The charge that a request owes inside its decision ([`admitted::charge_owed`]), made at its
/// step: `share` is what its deepest holder holds of its prompt, none where the decision reached
/// no naming. The word of the charge is left in `word`; answers the shed of a request that a limit
/// refuses. Cold: a request that owes no charge here runs none of it.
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

/// Keeps on the ticket that `step` answers the part that the limits charged its request as cached
/// (`word`), for the word of its turn
/// ([`Tickets::charged_cached`](super::tickets::Tickets::charged_cached)). Nothing where the step
/// answers no ticket, and nothing for a charge that holds no cached part.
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

/// What the step that owes a charge reads and writes ([`owing_step`]):
/// the charge that the request owes inside its decision
/// ([`admitted::Looked::Owed`]), and the word of that charge. The step
/// writes the word, and the request's pick keeps it
/// ([`charged_behind`]).
struct Owing<'o, 'd> {
    owed: &'o admitted::Owed<'d>,
    word: Cell<Charged>,
}

/// The step of a request sized by its estimate that owes no charge inside its decision
/// ([`single_sized`]), under `load_limits` that read the tokens left to prefill: they take it to
/// leave its prompt's tokens less what its deepest holder holds of them (`share`,
/// [`holders_share`]), by their own term's rule and floor ([`LoadLimits::left`]), and its whole
/// prompt with no share. Its body holds no test of a charge.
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

/// The step of a request that owes a charge inside its decision ([`single_sized`]): the rate
/// limits' charge first ([`charge_inside`]), then the admission's step where `load_limits` hold
/// the request, by its estimate (`share`, [`holders_share`]) where they read the tokens left to
/// prefill. A limit's refusal answers the request, and the hold takes no step. A ticket that the
/// hold answers keeps the part that was charged as cached ([`ticket_keeps`]).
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

/// [`single()`] for a request sized by its estimate: by `load_limits` that read the tokens left
/// to prefill ([`load_limited_step`]), by limits that charge its cached part by it (`owing`,
/// [`owing_step`]), or both. The step runs where the decision is handed the rows its binding's
/// profile named ([`single::SteppedBy`]); a charge's word is kept behind the pick ([`charged_behind`]).
///
/// # Invariants
/// - Every first ask is charged, judged and counted once, in that order ([`once`]); a decision that
///   reaches no naming takes the step behind it with no estimate: whole body uncached, whole prompt.
/// - A request the step answers has no stage asked, and its naming stores nothing: it leaves its
///   ticket or its refusal, and its count.
/// - Behind a step that passes, a keyed request is answered by its key's rows where they answer
///   ([`single::BehindStep`]); one the step answers reads none of them, so it renews no pin.
/// - A limit's refusal answers the request with the limit's shed, and the hold takes no step.
/// - A request the hold answers keeps its charge, as no lease tells its end; its ticket keeps the
///   part charged as cached ([`Tickets::charged_cached`](super::tickets::Tickets::charged_cached)).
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

/// [`single_sized`] behind the step of a request that owed a charge: `word` is kept behind the
/// pick under its seed, with its booking where the hold booked its part ([`Booking::keep_charged`])
/// or alone ([`charged`]). A word that names a limit of tokens is said beside the decision
/// ([`Beside::keep`]), as for one the limits' step charged ahead of its decision: its pick keeps
/// its lease, and that lease's end trues the limit up.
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

/// What a decision's form is answered at its step ([`single::SteppedBy`]):
/// `take` makes the step at the form's first ask and `taken` keeps it, so
/// a form asked again reads the first answer, with nothing judged or
/// counted a second time. None where the step lets the request go on.
pub(super) fn once<'m>(
    taken: &mut Option<Step<'m>>,
    take: impl FnOnce() -> Step<'m>,
) -> Option<Decision> {
    match taken.get_or_insert_with(take) {
        Step::Answer(answer) => Some(*answer),
        Step::Go | Step::Booked(_) => None,
    }
}

/// [`single()`] under a document that states a limit of tokens: `word`, what the limits charged
/// the request, is kept behind the same pick, with its booking ([`Booking::keep_charged`]) or
/// alone ([`charged`]). Load limits that read the tokens left to prefill take the step inside the
/// decision ([`single_sized`]), which keeps the booking itself; the word is then kept alone behind
/// that decision, under the same key.
///
/// `asker` is as [`single()`] takes it. A controller's request keeps its booking under its seed
/// here, and its controller moves it under the lease that it files; its caller hands the word of
/// none, as the word of its charge waits with the deciding thread ([`charged_unfiled`]). A
/// separate fn, so a document that states no limit of tokens runs [`single()`] unchanged.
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
                // If this charge came from a granted ticket that was not yet
                // consumed by `admit` (e.g. a custom worker panic in
                // `single_sized -> worker_verdicts`), clear the ticket's stored
                // cached estimate before calling `untrued` so a resubmission of
                // the same ticket cannot apply the same correction a second time.
                let should_untrue = match self.ticket {
                    Some(id) => self.tickets.take_charged_cached(id) != Some(0),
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
    let decide_own = booking.as_ref().map_or(own, |booking| booking.loaded(own));
    let unstepped = single::Unstepped;
    let mut decision = binding_labels::decide(
        decide_own, request, members, maker, late, loads, now, said, unstepped,
    );
    let booking = if let Some(booking) = booking {
        if all_overloaded(&decision) {
            let (next, booking) = retry_overloaded(
                own,
                load_limits,
                booking,
                request,
                members,
                maker,
                late,
                asker,
                loads,
                now,
                said,
                decision,
            );
            decision = next;
            if booking.is_none() {
                if let Decision::Queue(ref queue) = decision {
                    let cached = word.cached();
                    if cached != 0 {
                        own.tickets.charged_cached(queue.ticket, cached);
                    }
                }
            }
            booking
        } else {
            Some(booking)
        }
    } else {
        None
    };
    let key = Key::Seed(decision.trace().seed);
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

/// The decision of a made single request whose limits charge it by its
/// estimate ([`admitted::charge_looking`]): `owed` is the charge it owes.
/// The load limits that hold the request are found with no step taken
/// ([`Loaded::holding_limits`]), and the request is decided as one that is
/// sized by its estimate ([`single_sized`]): the rate limits charge it inside
/// its decision, the part of its body that its deepest holder holds to
/// their cached budgets and the rest to their uncached ones, and the
/// hold's step follows behind that charge. The request is a host's own:
/// the step is handed no asker.
///
/// A function of its own, out of line: a document whose limits state no
/// part of the input runs none of it.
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
    let load_limits = own.holding_limits(&request.facts, &[members], loads, now);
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

/// A pair's admission step ahead of its first decision, by the lists of
/// its two sides: what the pair's entry does with the answer
/// ([`super::pair::decided`]). `late` is the pair's request as the
/// engine's own call made it, and `asker` what a controller says beside
/// a pair it decides ([`Asker`]). A pair no admission holds, and one whose
/// admission keeps no booking, is decided as ever: the pair's entry
/// judges such a pair itself, ahead of its decision ([`admitted::pair`],
/// [`admitted::pair_unleased`]). A pair that is sized by its prefills'
/// column takes its step inside its decision, and is not asked here
/// ([`pair_inside`]).
pub(super) fn pair<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    sides: [&'m PoolMembers; 2],
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Step<'m> {
    match own.holding_limits(facts, &sides, loads, now) {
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

/// The load limits under which a pair's first decision takes its admission step inside itself,
/// handed its prefills' column ([`super::pair::PairStep`]): they hold the pair's band and read the
/// tokens left to prefill ([`LoadLimits::sized`]), the ask is its call's first, and the pair's own
/// profile reads who holds the prompt at the prefill phase, so its decision is handed that column
/// on every road. The pair is then sized by its estimate ([`pair_estimate`]).
///
/// `None` for every other pair. One that such load limits hold has no estimate (its profile names
/// no holder of its prefills, its pick states no holding, its send counts whole) and takes its step
/// ahead of its decision at its whole prompt ([`pair`]). An encode request is asked the same of the
/// lists of its road: its pair's two, and its encoders' behind them where it states an item and
/// its load limits may read their pool ([`super::encode`]). Its prefills' list is first, as a
/// pair's is.
#[inline]
pub(super) fn pair_inside<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    sides: [&'m PoolMembers; N],
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    // One test of the document's word for a pair of any other document, in
    // line at each caller.
    if !own.document.sizes || facts.attempt != 0 || !first_ask(late) {
        return None;
    }
    pair_reads_holders(own, facts, sides, loads, now)
}

/// [`pair_inside`]'s last two tests, under a document one of whose load limits reads the tokens
/// left to prefill: whether the pair's own profile reads who holds the prompt at the prefill phase
/// ([`Engine::reads_holders_at_prefill`](crate::engine::framework::Engine::reads_holders_at_prefill),
/// behind the document's own word), and whether such load limits hold its band. Cold: a pair of any
/// other document runs neither.
#[cold]
#[inline(never)]
fn pair_reads_holders<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    sides: [&'m PoolMembers; N],
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    let engine = own.document.spec.engine();
    let reads = engine.needs_for_phase(Phase::Prefill).affinity
        && engine.reads_holders_at_prefill(facts.model);
    if !reads {
        return None;
    }
    own.holding_limits(facts, &sides, loads, now)
        .filter(|load_limits| load_limits.sized())
}

/// The tokens of its prompt that `load_limits` take a pair to leave to
/// prefill, ahead of its pick: its prompt's tokens less what the deepest
/// holder among its prefills holds of them, by the prefills' column alone
/// ([`overlap::deepest`]), under the floor of the count that the load
/// limits' own term reads ([`LoadLimits::left`]). `cx` are the prefill
/// side's constraints, which state the prefills the pair can go to. The
/// whole prompt where the column names no holder among them.
pub(super) fn pair_estimate(
    own: Loaded<'_, '_>,
    load_limits: &LoadLimits,
    facts: &RequestFacts<'_>,
    prefills: &[AffinityFacts],
    cx: &Constraints<'_>,
) -> u32 {
    let stated = facts.prompt_size();
    let blocks = facts.blocks(own.document.spec.block_size());
    let deepest = overlap::deepest(Feed::Column(prefills), cx.places, blocks);
    load_limits.left(stated, deepest.share().held_of(stated))
}

/// Pool mask for a pair's two pools (`FIRST | DECODES`).
pub(super) const PAIR: u8 = FIRST | DECODES;

/// Inspects a returning ticket ahead of a sized decision without consuming a granted turn.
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

/// The admission step of a pair that is sized by its prefills' column
/// ([`pair_inside`]): [`sized_step`] over a pair's two pools.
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

/// The admission step of a request that is sized by its prefills' column
/// ([`pair_inside`]), over `road`, the pools of its own road: [`pair`]'s
/// step with `left`, the request's estimate of the tokens it leaves to
/// prefill, or its whole prompt where its decision was declined ahead of
/// that column. A pair's road is its two pools. An encode request's is its
/// pair's two, and the encoders' too where it states an item and its load
/// limits may read their pool. The part books the estimate on the prefills
/// and the whole prompt on the decodes: a decode worker prefills nothing.
/// No part books on a load limit of the encoders, which only gates. An
/// admission that keeps no booking judges and counts the same part.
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

/// Behind a decode call that issued the side of a pair, where the side's
/// stages hear of it: the pair's booking ends on the decodes' load limits.
/// `first` is the decision the pair holds and `lease` the lease it was
/// issued, as the call's host lends them. A count of sends took the
/// decode at that issue, and its dispatch counts no more. The record of
/// the booking stays until the pair's next word: the call may take no
/// decode ([`decode_stands_again`]).
pub(super) fn decode_taken(own: Loaded<'_, '_>, first: &Decision, lease: &Lease) {
    let Some(key) = lease_events::booked(first, lease) else {
        return;
    };
    if let Some(admitted) = own.document.spec.engine().admitted() {
        admitted.asked_by_call(key, false);
    }
}

/// Behind a decode call that issued the side of a pair, where the side's
/// sessions rule keeps it from the profile: no count of sends took the
/// decode at that issue, so the pair's booking stands on the decodes'
/// load limits until the decode's send, which the admissions' own count takes
/// ([`Booking::keep`]). Its prefill ends ahead of that send, and leaves
/// the part ([`Admitted::books_to_send`]).
///
/// [`Admitted::books_to_send`]: crate::engine::framework::admission::Admitted::books_to_send
pub(super) fn decode_kept(own: Loaded<'_, '_>, first: &Decision, lease: &Lease) {
    let Some(key) = lease_events::booked(first, lease) else {
        return;
    };
    if let Some(admitted) = own.document.spec.engine().admitted() {
        admitted.asked_by_call(key, true);
    }
}

/// Behind a decode call that took no decode: none of the decodes its
/// decision named could be sent to, or the walk over them panicked. The
/// call gave the side it issued up by name, and the pair stands as it
/// stood before the call, its decode chosen again. So its part stands on
/// the decodes' load limits again, under the booking's `key`: a decode that
/// stands chosen books on to its send, and the load limit reads the pair
/// until then ([`Admitted::books_again`]). The engine in force is asked:
/// behind a later document it keeps no booking of the pair, and nothing
/// stands again.
///
/// [`Admitted::books_again`]: crate::engine::framework::admission::Admitted::books_again
pub(super) fn decode_stands_again(own: Loaded<'_, '_>, key: Key) {
    if let Some(admitted) = own.document.spec.engine().admitted() {
        admitted.books_again(key);
    }
}

/// [`decode_taken`] and [`decode_kept`] under a document that states a limit of tokens; `kept` says
/// that the side's sessions rule keeps it from the profile. The call issued the side, so the word
/// of the pair's charge waits for the pair's next word ([`Admitted::asked`]): the decode's own end
/// trues the limits up, and the prefill's last word leaves the word for that end. A call that takes
/// no decode gives the side up by name, and the word stands with the chosen ones again, as the
/// pair's part does ([`decode_stands_again`]). Cold: its caller tests that document's word once.
///
/// [`Admitted::asked`]: crate::engine::framework::admission::Admitted::asked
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
