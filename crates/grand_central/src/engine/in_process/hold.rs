//! The admission step of an admission that holds requests (`mode:
//! enforce`), in a host's own process.
//!
//! A request of a band the admission holds is judged ahead of its decision
//! ([`step`]). It passes while a worker of each of its pools has room
//! beyond the turns out and no ticket of its model waits: one read of the
//! latch, with no lock taken and nothing written ([`LoadLimits::open`]).
//! An arrival takes no turn. Any other request of a
//! held band goes to the engine's file of tickets ([`Tickets::admit`]): it
//! takes a ticket, or it is refused at the cap and behind the close. The
//! decision's third answer, a queue ticket, names it to the host, which
//! waits for the ticket's turn and places the request again with it.
//!
//! **Under `count-only`** a request of a held band takes the same step and
//! no ticket. Where an admission that holds requests sends it to the file
//! of tickets, it is counted `would-hold` and decided at once. At a pool
//! that holds no worker it passes, as that file answers it. Under an
//! admission that keeps a booking ([`Hold::keeps`]) the part of a request
//! that passes stands on its picked workers to its send, as the next
//! paragraph says. One at the whole `share` reads the latch alone, and
//! keeps nothing.
//!
//! **A turn's end, and a booking's.** A turn is a waiting request's: its
//! ticket's turn counts as out until its placing call picks its workers
//! ([`LoadLimits::book`]). Ahead of its decision a request that passes
//! bears its step's word ([`Booking`]), which ends a ticket's turn at its
//! drop: a decision that unwinds leaves no turn out. Behind the decision
//! its pick bears the word ([`Targets::book`]): a ticket's turn ends, the
//! request's part goes on the workers that the pick names and stays there
//! until its send is counted, and that booking is kept by the key of its
//! request ([`Admitted::record`]): a single request's seed, a pair's
//! lease. The words of the lease end it, a pool at a time: a side's
//! dispatch, where the count of sends takes it, a side's release, and a
//! prefill's end that takes a decode with it which was never sent. A count
//! of sends takes a pair's decode where the side is issued: with its
//! prefill, at the pair's first decision, or at its decode call. So the
//! decodes' part of a pair ends behind that decision
//! ([`Booking::keep_pair`]) or that call ([`decode_taken`]), and only a
//! decode that stands chosen books on to its send. A decode call that
//! takes no decode leaves the pair as it stood, its decode chosen again,
//! and its part stands on its decode's worker again
//! ([`decode_stands_again`]). A request the decision places nowhere ends
//! its booking at once. A side its sessions rule keeps
//! from the profile is in no profile's count of sends: the admissions' own
//! count takes its send at its dispatch, a decode's too, and its part
//! books on to that dispatch ([`Booking::keep`]). Such a decode that was
//! issued, with its prefill or by its decode call ([`decode_kept`]), goes
//! at its own instant: its prefill's end leaves its part, and so does the
//! release of a prefill that never went. Its send or its release ends it.
//!
//! **A charge's word.** Under a document that states a limit of tokens,
//! what the limits charged a request is kept the same way in a host's own
//! process: behind its decision, where that picks a worker, under the same
//! key and the same lock ([`charged`]). The end of the side that states
//! the request's tokens takes it and trues the limits up, and a word that
//! gives that side up takes it untrued. A pair's decode that stands chosen
//! keeps the word apart until the side goes ([`keep_pair_charged`],
//! [`decode_taken_charged`]): the prefill's last word takes it where the
//! decode never went. A decode call that takes no decode leaves the word
//! with the chosen ones again, as it leaves the pair's part. Such a
//! document keeps the word here whether or not an admission of it keeps a
//! booking. A request that a controller decides keeps no word under a key
//! here: the word waits with the thread that decided it, a single
//! request's ([`charged_unfiled`]) and a pair's ([`Unfiled`]), and that
//! thread's filing keeps it under the lease that it files
//! ([`take_unfiled`]). A seed is its gateway's to state, so a word that
//! waited under one could be taken by another request of that seed. An
//! encode request that a controller decides keeps its word the same way,
//! as its pair's ([`Unfiled`]): its pick is filed its pair's lease.
//!
//! **A charge by the estimate.** Under a limit that states an input kind,
//! a made single request is charged inside its decision, where the part
//! of its body that a worker holds is estimated, and its admission step
//! follows behind that charge ([`single_estimated`]): the limits, the
//! hold, the profile, as under every admission. It is the step that
//! load limits of the tokens left to prefill take inside a decision, and one
//! function takes both ([`single_sized`]). A request that takes a ticket
//! there was charged, and its ticket keeps the part that was charged as
//! cached for the word of its turn.
//!
//! **Who is asked.** A document one of whose admissions keeps a booking
//! sends a made single request here behind the judge every admission's
//! request passes ([`admitted::judge`]), and a pair of a band it holds at
//! the pair's entry ([`super::pair::decided`]). A request is asked once a
//! placing call: a decision the call makes again passes with no part
//! booked, as a retry does. A request of an admission that keeps no
//! booking is judged by the step inside that judge, and is decided on
//! the road every other request takes. Under load limits that read the
//! tokens left to prefill, a pair whose own profile reads who holds the
//! prompt at the prefill phase takes its step inside its first decision,
//! under either kind of admission ([`pair_inside`]).
//!
//! Of a host's own calls the placing calls alone take a ticket back. A
//! request that its host decides by a maker of its own passes the same
//! step, and that call hands no ticket back: such a host gives up each
//! ticket it is answered. A pair at an entry that issues no lease is
//! asked there under `count-only`, and its booking ends at once
//! ([`admitted::pair_unleased`]).
//!
//! A controller decides by a maker of its own too. It states the ticket
//! of a gateway's ask at an entry of its own, beside the request
//! ([`Asker`]). A pair it decides is asked at that entry, ahead of the
//! pair's decision. It issues the pair's sides behind that decision, at
//! its filing: the pair's booking is kept whole until then
//! ([`Booking::keep_unfiled`]). Its engine is built at the whole
//! `share`, so its admission keeps a booking under `enforce` alone.
//!
//! [`Tickets::admit`]: super::tickets::Tickets::admit
//! [`Targets::book`]: crate::engine::decision::Targets::book
//! [`Admitted::record`]: crate::engine::framework::admission::Admitted::record
//! [`Hold::keeps`]: crate::engine::framework::admission::Hold::keeps

use std::{
    cell::Cell,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    admitted, binding_labels,
    made::{first_ask, unjudged, Made},
    overlap, put_out,
    request::{would_refuse_into, Ticket},
    single,
    tickets::{self, Asked},
    with_shadow::Beside,
    Loaded, PoolMembers,
};
use crate::{
    engine::{
        affinity_feed::Feed,
        decision::{
            Decision, LimitAmount, Pick, Queue, Share, Shed, ShedReason, Trace, ADMISSION,
            ADMISSION_CLOSED,
        },
        decision_engine::{DecideOutcome, Request, RequestMaker},
        framework::{
            admission::{booked::Key, Judged, LoadLimits, Part, DECODES, ENCODERS, FIRST},
            limits::Charged,
        },
        lease_events,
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
    /// The wait left to that ticket on its host's clock
    /// ([`Asked::wait_left`]). A controller states none: its file keeps
    /// each ticket's own deadline.
    pub(crate) wait_left: Option<Duration>,
    /// The word a new ticket's number is minted under
    /// ([`Asked::minted_under`]).
    pub(crate) minted_under: u64,
    /// Whether the host holds requests ([`Asked::holds`]).
    pub(crate) holds: bool,
    /// The gateway whose request it is ([`Asked::gateway`]).
    pub(crate) gateway: GatewayId,
    /// The size of the request's body in tokens, as a controller's ask
    /// states it (`DecideRequest.body_tokens`): what a limit of tokens
    /// charges the request ([`super::admitted::charge`]). Zero where the
    /// ask states none.
    pub(crate) body_tokens: u32,
}

impl Asker {
    /// A host's own process: the ticket its placing call `carried`, a
    /// number under the host's own word, and a host that holds. A spec
    /// whose admission holds requests is refused for a host that does not
    /// say so, so the step asks no second time. It states no size here:
    /// the limits' step reads a host's own off its placing call
    /// ([`body_tokens`](super::made::body_tokens)).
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
}

impl Drop for Booking<'_> {
    fn drop(&mut self) {
        if self.turn {
            self.load_limits.unbook(self.pools);
        }
    }
}

impl Booking<'_> {
    /// Ends the value behind its decision. A ticket's turn ends on every
    /// pool, and the order's next ticket may take its turn: the orders are
    /// woken where that is owed. An arrival took no turn, and wakes nobody.
    #[inline(always)]
    fn end(self, own: Loaded<'_, '_>) {
        let turn = self.turn;
        drop(self);
        if turn {
            own.wake_owed(own.document);
        }
    }

    /// Keeps the booking behind `decision`, under `key`, or ends it:
    /// `later` are the pools whose send a count takes behind this
    /// decision. It is kept on the pools of `later`, and on the pool of a
    /// side its sessions rule keeps from the profile
    /// ([`lease_events::stages_hear`]), whose send the admissions' own
    /// count takes at its dispatch: the pick
    /// then bears the word ([`Targets::book`]), and the words of its lease
    /// end the booking. A kept decode issued with its prefill goes at its
    /// own instant: its part stays past its prefill's end
    /// ([`Admitted::books_to_send`]). Every other pool ends here, and so
    /// does the whole booking of a decision that picks no worker, of a
    /// pick that takes no word, and of a key that keeps a booking already.
    ///
    /// [`Targets::book`]: crate::engine::decision::Targets::book
    /// [`Admitted::books_to_send`]: crate::engine::framework::admission::Admitted::books_to_send
    fn keep(self, own: Loaded<'_, '_>, later: u8, key: Key, decision: &mut Decision) {
        // A side its sessions rule keeps from the profile is counted at
        // its dispatch, by the admissions' own count: a decode's too,
        // which no issue counted. Its pool books on to that dispatch,
        // whatever `later` says of it.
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
        if let (Decision::Pick(pick), Some(admitted)) = (decision, admitted) {
            let picked = pick.targets.first().filter(|_| heard != 0);
            let kept = picked
                .is_some_and(|on| admitted.record(key, self.load_limits, self.part, heard, on));
            if kept {
                if !pick.targets.book() {
                    // A pick that takes no word tells no end: its record
                    // goes, and its part comes off its workers with it.
                    admitted.unbook(key, heard);
                } else if to_send {
                    admitted.books_to_send(key);
                }
            }
        }
        // A ticket's turn ends here on every pool, behind the part that
        // the pick's workers took: the request is placed, or goes nowhere.
        self.end(own);
    }

    /// [`Self::keep`] under a document that states a limit of tokens:
    /// what the limits charged the request, `charged`, is kept under the
    /// same key. Where the decision picks a worker it stands beside the
    /// booking, under the key's one lock
    /// ([`Admitted::record_charged`]), and alone where no pool books on
    /// ([`Admitted::charged`]). The booking is kept on the pools that
    /// [`Self::keep`] keeps it on, and ends as there.
    ///
    /// A function of its own, and no word of [`Self::keep`]: a document
    /// that states no limit of tokens runs that one as it stood.
    ///
    /// [`Admitted::record_charged`]: crate::engine::framework::admission::Admitted::record_charged
    /// [`Admitted::charged`]: crate::engine::framework::admission::Admitted::charged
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
        if let (Decision::Pick(pick), Some(admitted)) = (decision, admitted) {
            let picked = pick.targets.first().copied().filter(|_| heard != 0);
            let Some(on) = picked else {
                // No pool books on: the word stands alone.
                admitted.charged(key, charged);
                return self.end(own);
            };
            if admitted.record_charged(key, (self.load_limits, self.part, heard, &on), charged) {
                if !pick.targets.book() {
                    // A pick that takes no word tells no end: its record
                    // goes, and its part comes off its workers with it.
                    admitted.unbook(key, heard);
                } else if to_send {
                    admitted.books_to_send(key);
                }
            }
        }
        // A ticket's turn ends here on every pool, behind the part that
        // the pick's workers took: the request is placed, or goes nowhere.
        self.end(own);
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

/// Keeps what the limits charged a request, `charged`, behind its
/// `decision` and under `key`: a single request's seed, a pair's lease
/// ([`Admitted::charged`]). The end of the request's lease takes the word
/// and trues the limits up ([`Admitted::settled`]). A word of no limit is
/// kept nowhere, and so is the word of a decision that picks no worker: a
/// request that is shed or takes a ticket keeps its charge, and no lease
/// tells its end. A key that keeps a word already keeps its own.
///
/// For a request that books no part, and for one of load limits that read the
/// tokens left to prefill, whose road keeps its booking itself
/// ([`single_charged`]). Any other keeps the word with its booking
/// ([`Booking::keep_charged`]).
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
    /// The word of what the limits charged the request that the calling
    /// thread decided last for a host that files leases itself, a
    /// controller, until the thread files that request's pick: a single
    /// request's ([`charged_unfiled`]) or a pair's ([`Unfiled::keep`]),
    /// taken at the filing ([`take_unfiled`]). The word of no limit where
    /// none waits.
    static UNFILED: Cell<Charged> = const { Cell::new(Charged::NONE) };
}

/// Leaves `word` with the calling thread ([`UNFILED`]), for the filing
/// that the thread runs behind its decision.
///
/// The cell stands empty at each put: the thread's filing took its last
/// word, or the thread took it where it counted a frame's fault
/// ([`take_unfiled`]). A debug build asserts that. A road that decided a
/// charged request and then neither filed its pick nor took the word would
/// leave it for the thread's next filing, which would keep it under
/// another request's lease: such a road fails its cases here.
fn leave_unfiled(word: Charged) {
    debug_assert!(
        !UNFILED.get().any(),
        "a word waits unfiled with this thread at a put: {:?}",
        UNFILED.get()
    );
    UNFILED.set(word);
}

/// [`charged`] for a single request that a controller decides: `word` is
/// kept under no key, and waits with the calling thread. The thread that
/// decides such a request files its pick's lease in the same turn, and
/// takes the word there ([`take_unfiled`]): its host keeps it under the
/// lease's number from then on.
///
/// A request's seed is its gateway's to state. Two requests of one seed,
/// decided on two threads, would meet under it between their decisions
/// and their filings, and one would take the other's word. Each thread
/// holds its own request's word alone.
///
/// A decision that picks no worker leaves no word, as under [`charged`].
/// The test is the filing's own: a pick that names a first target. So a
/// word is left for no decision that its host files nothing for. The word
/// is left as the last step of the request's road ([`leave_unfiled`]).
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
    /// The amount that a rate limit under `count-only` had no room for at
    /// the request that the calling thread decides for a controller
    /// ([`would_refuse_unfiled`]), until the thread takes it behind that
    /// request's decision ([`take_would_refuse`]). None where no such
    /// limit lacked.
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

/// [`Booking::keep_pair`] under a document that states a limit of tokens:
/// behind a pair's first decision and its issue, what the limits charged
/// the pair, `word`, is kept under the pair's lease. It is kept with the
/// pair's `booking`, under one lock, where the pair booked its part, and
/// alone where it booked none ([`charged`]). Nothing is kept where the
/// decision issued no lease, and a booking ends there.
///
/// A decode that the request sends `later` stands chosen behind this
/// decision: nothing was issued for the side. Its pair's word stands apart
/// until the side goes ([`Admitted::stands_chosen`]), so the prefill's
/// last word ends the charge of a pair whose decode never went, and no
/// other pair's.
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

/// What the admission of a pair leaves for behind the pair's decision, at
/// the entry of a host that files the pair's lease itself, a controller
/// ([`Loaded::decide_without_lease_beside`]): the part that the hold booked
/// for the pair, and under a document that states a limit of tokens the
/// word of what the limits charged it. An encode request's entry at that
/// host leaves the same for behind its own decision, under such a document
/// ([`Loaded::decide_encode_without_lease`]): its pick is filed its pair's
/// lease.
///
/// One value holds the two, so the entry tests once behind the decision
/// for both ([`Self::keep`]). A pair that booked no part and that no limit
/// of tokens charged has none ([`Self::of`]): it pays that one test, as it
/// paid it for the booking alone.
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

    /// Behind the pair's `decision`. The booking is kept under the
    /// request's seed, as under any document ([`Booking::keep_unfiled`]).
    /// The word waits with the calling thread under no key, as a single
    /// request's does ([`charged_unfiled`]).
    ///
    /// The thread files the pair's lease in the same turn and takes the
    /// word there ([`take_unfiled`]). Its host keeps it under the lease's
    /// number from then on, and says there that a decode which its request
    /// sends later stands chosen ([`Admitted::stands_chosen`]). The words
    /// that its file tells of the lease end the word of the charge.
    ///
    /// A decision that picks no pair leaves no word. The test is the
    /// pair's filing's own: a pick whose first target names its decode. So
    /// a word is left for no decision that its host files nothing for.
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

/// The admission step of the request `facts` state under `load_limits`, the
/// load limits of an admission that holds its band, in either mode, ahead of
/// its decision: `road` are the pools of its road, a single
/// request's one or a pair's prefills and decodes, with the encoders'
/// beside those for a request with an item
/// ([`ENCODERS`]). Its part
/// books on the first two alone: no request books on a load limit of the
/// encoders. `late` is the request
/// as the engine's own call made it, which names the ticket its host
/// hands back with it ([`Made::ticket`]). `asker` is what a controller
/// says beside the request: the ticket it hands back, the word a new
/// ticket is minted under, and whether the host holds. With none the
/// request is a host's own ([`Asker::own`]).
///
/// A first decision passes, takes a ticket or is refused, and the answer
/// is counted: a pass at a ticket's turn is the ticket's, and is not
/// counted again. Such a pass books on by the part the turn booked: what
/// ends is what was booked, whatever size the request states at its
/// turn. A ticket that still waits and is answered again is not counted
/// again either. Neither is any answer under `enforce` to a request that
/// states a ticket its host minted itself ([`first_answer`]).
///
/// A request that had its turn is not held again: a decision with an
/// attempt above zero passes the step. So does a decision that a placing
/// call makes again, past targets it could not send to ([`first_ask`]):
/// the request was asked at the call's first. The word is the call's own,
/// so a request that a stage places from inside that later decision is
/// asked here as any other. An ask that its host states as made again,
/// with no ticket, passes by the same test: the request was asked here
/// at its first ask.
///
/// One request that does not fit is held all the same under no load
/// limit that reads a report ([`LoadLimits::reads_reports`]): the one
/// that the call asking a controller hands to its host's own engine with
/// no answer ([`unjudged`]). A host under a controller hears no load
/// report, so such a load limit counts no worker there. The request goes
/// on in either mode: it takes no ticket, books no part and counts no
/// answer. Under load limits that count sends alone it is judged as any
/// arrival is, by this host's own count.
///
/// So does every request that states no ticket, once the load limits know
/// that their host hears no load report
/// ([`LoadLimits::hears_no_report`]). One that the engine's own placing
/// call brings, as a route that asks no controller makes it, is held there
/// as little as one that had no answer. A request that states a ticket
/// takes its turn's booking as before.
///
/// Under `count-only` the same judgment counts and holds nothing. A request
/// that does not pass is counted `would-hold` and decided at once, with
/// no part booked: no ticket is issued, and none is taken back. At a pool
/// of its road that holds no worker it passes with nothing booked, as the
/// file of tickets answers it under `enforce`
/// ([`LoadLimits::unstaffed_on`]): its decision sheds it there. A pool off its
/// road sheds it nowhere, so a request with no item does not pass by the
/// encoders' pool. An
/// admission that keeps no booking reads the latch alone, and takes no
/// turn.
///
/// `keeps` is the admission's own word ([`Hold::keeps`]), as the caller
/// read it: each caller stands on one side of it. The step
/// is in line there, so each holds the road of its side alone: one step
/// in the source. The judge of an admission that keeps no booking runs
/// the judgment and the count, and a road that keeps a booking holds no
/// instruction of that judgment. The road through the file of tickets is
/// out of line ([`filed`]).
///
/// The request has no estimate of the tokens it leaves to prefill. Load limits
/// that read them ([`LoadLimits::sized`]) count it at its whole prompt
/// ([`LoadLimits::left`]), so what its booking moves in, its end moves out. A
/// pair, or a request with an item, that a binding of the `single` plan
/// covers is asked of such load limits ahead of its decline. A single request
/// of such load limits takes the step with its estimate ([`single_sized`]),
/// and so does a pair that is sized by its prefills' column
/// ([`pair_step`]), or an encode request that is ([`sized_step`]). A
/// caller that read the load limits' word ahead of the step reads it once:
/// the step is in line there.
///
/// [`Hold::keeps`]: crate::engine::framework::admission::Hold::keeps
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

/// The one body of the step ([`step`]). `left` is the load limits' second
/// word ([`LoadLimits::sized`]), read by the caller as the first is: under
/// load limits that read the tokens left to prefill, the request's estimate
/// of them ([`load_limited_step`]) or its whole prompt where it has none
/// ([`step`]), and none under any other load limits. In line at each
/// caller, with both words settled there.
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
    // A worker of each pool has room beyond the turns out, and no ticket
    // waits: the request passes behind the latch alone. It takes no turn
    // and no lock, and writes no count. Under an admission that keeps a
    // booking its part goes on the workers that its decision picks.
    if ticket.is_none() && load_limits.open() {
        let booked = keeps.then_some((part, booked_on));
        return passed(load_limits, facts, true, booked, false);
    }
    if ticket.is_none() && load_limits.hold().entries.banded() {
        // An admission whose entries reserve room, or may put a request
        // out, is never open by that word ([`LoadLimits::open`]): its
        // request is judged here, by its band's own marks
        // ([`under_reserve`]). Any other admission reads the entries' word
        // behind a latch that is not open, and none where it is.
        let (booked, fits) = under_reserve(load_limits, part, booked_on, keeps, facts);
        if fits {
            let booked = booked.then_some((part, booked_on));
            return passed(load_limits, facts, true, booked, false);
        }
        // Under entries that may put a request out, an arrival that does
        // not fit goes on to the file's road as any request does. Its
        // look for a request to put out runs behind its ticket's filing
        // ([`tickets::Tickets::admit`]), and its offer where it passes at
        // the file ([`filed`]). The step's answer keeps one writer out of
        // line, the file's road: as a second one, a road of that right
        // cost the request of every other admission eighteen instructions
        // at each caller of the step, counted with Callgrind.
    }
    // A request that the call asking a controller hands on with no answer
    // is held under no load limit that reads a report ([`unjudged`]). Its
    // host hears no load report under a controller, so such a load limit
    // counts no worker there, and would hold the request to its longest
    // wait. The request goes on, with no ticket and no count.
    if unjudged(late) && load_limits.reads_reports() {
        return Step::Go;
    }
    // So does one that states no ticket, by whichever call, once the load
    // limits know of such a host ([`LoadLimits::hears_no_report`]). That
    // word is one byte, read here; the rest of the rule stands out of
    // line ([`unheard`]). Both tests stand behind the load limits' own
    // pass: a request that fits runs neither, and neither keeps a word
    // of the request across that pass.
    if load_limits.hears_no_report() && unheard(load_limits, late, asker, enforce) {
        return Step::Go;
    }
    if !enforce {
        // No ticket under `count-only`: the count says what the file of
        // tickets would answer, and the request is decided at once. That
        // file passes a request at a pool that holds no worker, with
        // nothing booked. The pool is one of the request's own road.
        if load_limits.unstaffed_on(road) {
            return passed(load_limits, facts, true, None, false);
        }
        load_limits.count(facts.priority, Judged::WouldHold);
        return Step::Go;
    }
    // The file of tickets reads the pools a part books, and no pool of
    // the encoders. A first ask with an item whose encoders' lists hold
    // no worker passes here with nothing booked, as under `count-only`: its
    // decision sheds it there. One that comes back with a ticket takes
    // its turn's booking at the file.
    if ticket.is_none() && road & ENCODERS != 0 && load_limits.unstaffed_on(ENCODERS) {
        return passed(load_limits, facts, true, None, false);
    }
    filed(own, load_limits, facts, (part, booked_on), late, asker, now)
}

/// The step's judgment of the request of `facts` under an admission whose
/// entries reserve room (`reserved_share`): whether its part goes on its
/// picked workers, and whether it passes. It passes by its band's own word
/// of the latch ([`LoadLimits::open_at`]), which stands by the band's own
/// mark on every load limit, and it takes no turn. So a pool whose workers
/// have no room for the bands under a reserve passes a band over it. Out
/// of line and cold:
/// the step stands in line at each caller, and the hint lays this call's
/// arm out of the road of a request whose admission reserves nothing, which
/// holds no instruction of a level.
///
/// The request of an admission whose entries may put a placed request out
/// takes the same arm, and is judged apart ([`under_right`]).
#[cold]
#[inline(never)]
fn under_reserve(
    load_limits: &LoadLimits,
    part: Part,
    pools: u8,
    keeps: bool,
    facts: &RequestFacts<'_>,
) -> (bool, bool) {
    // The entries reserve room, or may put a request out, or both: the
    // step read that as one word. The second kind is judged apart, and a
    // request under a reserve alone reads its level with no second test
    // of that word.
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

/// [`under_reserve`] under entries that may put a placed request out
/// (`can_preempt`): such an admission is never open by its latch's one
/// word either. The request is judged by its band's own marks, at the
/// level the entries' reserves give it, and at the highest where none
/// reserves.
///
/// A request whose part stands booked is offered to the list of the
/// requests an arrival may put out, under its own seed
/// ([`put_out::offer`]): it is listed where its host placed it through the
/// call that takes that wait, and where its band lies under an entry with
/// the right. Any other request pays the offer's two reads. A part that
/// weighs on no load limit is no booking ([`passed`]), and its request is
/// offered to no list.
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
        put_out::offer(load_limits, part, pools, band, facts.seed);
    }
    judged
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
    if counted {
        load_limits.count(facts.priority, Judged::Passed);
    }
    let Some((part, pools)) = booked else {
        return Step::Go;
    };
    let booking = Booking {
        load_limits,
        part,
        pools,
        turn,
    };
    if load_limits.prices_sends() {
        return Step::Booked(booking);
    }
    // A part that weighs on no load limit is no booking: no count of sends
    // would end it. A ticket's turn ends here, at the value's drop.
    Step::Go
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

/// Whether a request that did not pass, under load limits whose host
/// hears no load report ([`LoadLimits::hears_no_report`]), is held under
/// none of them: it states no ticket, and a load limit of theirs reads a
/// report ([`LoadLimits::reads_reports`]). One that states a ticket takes
/// its turn as before.
///
/// Out of line and cold, behind the host's one byte: in a host that hears
/// load reports a request runs none of it. The ticket is read here off
/// what the step was handed ([`stated`]). In line the rule read the
/// step's own reading of it, which then stayed in a register across the
/// load limits' pass: every request paid for that, one that fits too,
/// counted with Callgrind.
#[cold]
#[inline(never)]
fn unheard(
    load_limits: &LoadLimits,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    enforce: bool,
) -> bool {
    stated(late, asker, enforce).is_none() && load_limits.reads_reports()
}

/// Whether the word the file was handed of a request is its host's own
/// process's: such a host mints under the bit of its own ids, and a
/// controller under its term. Out of line and cold, and read off what
/// the file was handed: only a request that states a number of the
/// unanswered kind calls it. Every request of the file's road pays one
/// instruction for the word's place in the frame, counted with
/// Callgrind: in line the test cost three.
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

/// Whether an answer to the request of `asked`, which states the ticket
/// `stated`, is its first, which the hold counts. It is not where its
/// host minted that ticket itself ([`hosts_own`]). The file judges and
/// books such a request as a new arrival, and the hold counts no pass,
/// ticket or refusal of it.
///
/// The step reads a ticket under `enforce` alone. Where a later document
/// turns the admission to `count-only` while such a ticket waits, the step
/// counts the request by that mode, as it counts one on a ticket of the
/// engine's own file: the requests' rows are the later mode's.
#[inline(always)]
fn first_answer(asked: &Asked<'_>, stated: Option<u64>) -> bool {
    !stated.is_some_and(|stated| hosts_own(asked, stated))
}

/// The step's road through the engine's file of tickets, under `enforce`:
/// no worker of a pool has room, a ticket waits, the turn did not stand, or
/// the request comes back with a ticket. `part` is the request's, with the
/// pools it books. `late` and `asker` are the step's own: the file reads
/// the whole word of the request's asker, a controller's or the host's
/// own ([`Asker::own`]). Out of line: the step's first rows stand in line
/// at its callers without it.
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
    let refused = |judged, reason, emptied_by, retry_after_secs| {
        if first_answer(&asked, asker.ticket) {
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
    match own.tickets.admit(&asked, room, own.document, now) {
        // A new arrival's pass is counted, whatever ticket it stated but
        // one its host minted itself.
        tickets::Admitted::Arrived { booked } => {
            // Under entries that may put a placed request out, an arrival
            // that passes here with its part booked, having not fit at the
            // step, is offered to the list as one that fits at the step is
            // ([`offered`]). The test stands on this answer's arm alone,
            // behind a part that stands booked and ahead of the pass,
            // which the arm writes as its answer as it did.
            if booked.is_some() && room.hold().entries.puts_out() {
                offered(room, asker.ticket, (part, booked_on), facts);
            }
            passed(
                load_limits,
                facts,
                first_answer(&asked, asker.ticket),
                booked,
                false,
            )
        }
        // A turn's pass is its ticket's, and so is the pass of an earlier
        // document's request that states one.
        tickets::Admitted::Passed { booked } => {
            passed(load_limits, facts, asker.ticket.is_none(), booked, true)
        }
        tickets::Admitted::Held {
            id,
            max_wait_micros,
            filed,
        } => {
            // A held request is counted where the file files its ticket,
            // under whatever number: its own ticket that waits on was
            // counted there, and one its host minted itself at that mint.
            // A request that states no ticket is filed at every such
            // answer: a release build reads neither word for it, and a
            // debug build holds the file to that rule.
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
            refused(judged, reason, ADMISSION, retry_after_secs)
        }
        tickets::Admitted::Closed { retry_after_secs } => {
            let reason = ShedReason::PolicyDeclined;
            refused(Judged::Closed, reason, ADMISSION_CLOSED, retry_after_secs)
        }
    }
}

/// The offer of an arrival that passed at the file with its part booked,
/// under entries that may put a placed request out (`can_preempt`): it did
/// not fit at the step, and is offered to the list as a request that fits
/// there is ([`under_right`]), under its own seed. Such an arrival states
/// no ticket, and its part weighs on a load limit: the step keeps the
/// booking of no other part ([`passed`]), and a request with no booking is
/// offered to no list.
///
/// Out of line and cold, behind the one test of the file road's arrived
/// arm ([`filed`]): a request of any other admission runs none of it.
#[cold]
#[inline(never)]
fn offered(
    load_limits: &LoadLimits,
    stated: Option<u64>,
    (part, pools): (Part, u8),
    facts: &RequestFacts<'_>,
) {
    if stated.is_none() && load_limits.prices_sends() {
        put_out::offer(load_limits, part, pools, facts.priority, facts.seed);
    }
}

/// The decision of a made single request that `load_limits` hold, the load
/// limits of an admission that keeps a booking ([`admitted::judge`]): its
/// admission step, and behind a pass the decision every request of such a
/// document takes ([`binding_labels::decide`]). A request that books its
/// part is decided here, so that its booking is kept behind its pick
/// ([`Booking::keep`]) or ended where the decision placed it nowhere.
///
/// `asker` is what a controller says of the ask beside its request. With
/// none the request is a host's own: the ticket is the one its placing
/// call carries ([`Asker::own`]).
///
/// Load limits that read the tokens left to prefill size the request by its
/// estimate, which its decision's naming makes: such a request takes its
/// step inside that decision ([`single_sized`]), under either kind of
/// admission. One read of the load limits' word says so.
///
/// Out of line and cold, behind the judge's answer: a request no admission
/// holds runs none of it.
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

/// The share of its prompt that the deepest holder of a request holds,
/// among the workers it can go to, ahead of its pick
/// ([`overlap::deepest`]): what a request is sized by where its step is
/// taken inside its decision ([`single_sized`]). `facts` are the request's
/// as its decision is made over them, with the rows its binding's profile
/// named, and `cx` its constraints, which state the workers it can go to.
///
/// None where no estimate is to be had: the request's own profile reads
/// no holders, so that its pick states no holding and its send counts
/// whole. `owed` says that the request owes a charge by this estimate.
/// Only a profile that reads the holders is owed one
/// ([`admitted::charge_looking`]), so the profile is not asked again.
///
/// One caller, the step's closure, ahead of the split between the step
/// that owes no charge and the step that owes one: the holders are read
/// once for either, and that read is compiled in line there.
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

/// The charge that a request owes inside its decision
/// ([`admitted::charge_owed`]), made at its step: `share` is what its
/// deepest holder holds of its prompt, and none where the decision reached
/// no naming. The word of the charge is left in `word`. Answers the shed
/// of a request that a limit refuses.
///
/// Cold and out of line: a request that owes no charge here, one of load limits
/// that read the tokens left to prefill and of no such rate limit, runs none of
/// it.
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

/// Keeps on the ticket that `step` answers the part that the limits
/// charged its request as cached (`word`), for the word of its turn
/// ([`Tickets::charged_cached`]). Nothing where the step answers no
/// ticket, and nothing for a charge that holds no cached part. Cold and
/// out of line, as [`charge_inside`] is.
///
/// [`Tickets::charged_cached`]: super::tickets::Tickets::charged_cached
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

/// The step of a request that is sized by its estimate and owes no charge
/// inside its decision ([`single_sized`]): the admission's step by
/// `load_limits` that read the tokens left to prefill, under no rate limit
/// by an input kind. `share` is what the request's deepest holder holds of
/// its prompt ([`holders_share`]): none where no estimate is to be had, and
/// behind a decision that reached no naming. The load limits take the
/// request to leave to prefill its prompt's tokens less what that holder
/// holds of them, by the rule and under the floor of the count that their
/// own term reads ([`LoadLimits::left`]), and its whole prompt with no
/// share.
///
/// In line at its two callers. It is the step those load limits took before a
/// rate limit charged by an estimate: its body holds no test of a charge and
/// no word of one.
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

/// The step of a request that owes a charge inside its decision
/// ([`single_sized`]): the rate limits' charge first ([`charge_inside`]), and
/// then the admission's step where `load_limits` hold the request, by its
/// estimate where they read the tokens left to prefill. `share` is what
/// the request's deepest holder holds of its prompt ([`holders_share`]):
/// none behind a decision that reached no naming, where no estimate is
/// to be had.
///
/// A limit's refusal answers the request, and the hold takes no step. A
/// ticket that the hold answers keeps the part that was charged as cached
/// ([`ticket_keeps`]).
///
/// Cold and out of line: a request that owes no charge tests for this
/// step, and runs none of it.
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

/// [`single()`] for a request that is sized by its estimate: its step is
/// taken where its decision is handed the rows its binding's profile
/// named. The road is stated the step ([`single::SteppedBy`]), and the
/// form that decides runs behind it. Two things size a request so, and
/// one request may meet both:
///
/// - `load_limits` that read the tokens left to prefill
///   ([`LoadLimits::sized`]), of an admission that keeps a booking or of
///   one that keeps none. The request's part is one request and its
///   estimate ([`load_limited_step`]).
/// - Limits that charge the request by the estimate of its cached part,
///   `owing` ([`admitted::charge_looking`]). They charge the part of its
///   body that its deepest holder holds to their cached budgets, and the
///   rest to their uncached ones ([`admitted::charge_owed`]). The
///   admission's step follows behind that charge, where `load_limits` hold the
///   request, whatever they read: the rate limits, the hold, the profile.
///
/// A request the step answers has no stage asked, and its naming stores
/// nothing: it leaves its ticket or its refusal, and its count. One that
/// a limit refuses is answered the limit's shed, and the hold takes no
/// step. One that the hold answers keeps its charge: no lease tells its
/// end. Its ticket keeps the part that was charged as cached, for the
/// word of its turn ([`Tickets::charged_cached`]).
///
/// Behind a step that passes, a keyed request is answered by the rows its
/// key names where they answer ([`single::BehindStep`]), as under load
/// limits of any other term. A request the step answers reads none of them,
/// so it renews no pin.
///
/// The step is taken once ([`once`]). A decision that reaches no naming,
/// which declines the request ahead of its rows, takes the step behind it
/// with no estimate: its whole body as uncached, and its whole prompt on
/// the load limits. So every first ask is charged, judged and counted once, in
/// that order. A request that is owed no step is decided as ever
/// ([`step`]).
///
/// The word of a charge made here is kept behind the request's pick,
/// under its seed ([`charged_behind`]).
///
/// One function for both, and one step, so the road is compiled once for
/// the two. The holders are read once, ahead of the step
/// ([`holders_share`]). A request that owes no charge tests for the other
/// step where its step is taken and once more behind its decision, and
/// runs none of it: its step is the one that load limits that read the tokens
/// left to prefill took before a rate limit charged by an estimate
/// ([`load_limited_step`]). The step that owes a charge stands out of line
/// ([`owing_step`]).
///
/// [`Tickets::charged_cached`]: super::tickets::Tickets::charged_cached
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

/// [`single_sized`] behind the step of a request that owed a charge:
/// `word`, the word of that charge, is kept behind the request's pick,
/// under its seed: with its booking where the hold booked its part
/// ([`Booking::keep_charged`]), or alone ([`charged`]). A request whose
/// word names a limit of tokens says so beside its decision
/// ([`Beside::keep`]), as one that the limits' step charged ahead of its
/// decision does: its pick keeps its lease, and that lease's end trues
/// the limit up.
///
/// Cold and out of line, as [`owing_step`] is.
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

/// [`single()`] under a document that states a limit of tokens: what the
/// limits charged the request, `word`, is kept behind the same pick, with
/// its booking ([`Booking::keep_charged`]) or alone ([`charged`]).
///
/// `asker` is what a controller says of the ask beside its request, as
/// [`single()`] takes it. With none the request is a host's own. A
/// controller's request keeps its booking under its seed here, and its
/// controller moves it under the lease that it files. Its caller hands
/// the word of none for it: the word of its charge waits with the
/// deciding thread, under no seed ([`charged_unfiled`]).
///
/// Load limits that read the tokens left to prefill take the request's step
/// inside its decision ([`single_sized`]), which keeps its booking
/// itself. The word is then kept alone behind that decision, under the
/// same key ([`charged`]).
///
/// A function of its own, out of line: a document that states no limit of
/// tokens runs none of it, and runs [`single()`] as it stood.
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
        Step::Answer(decision) => return decision,
        Step::Booked(booking) => Some(booking),
    };
    let unstepped = single::Unstepped;
    let mut decision = binding_labels::decide(
        own, request, members, maker, late, loads, now, said, unstepped,
    );
    let key = Key::Seed(decision.trace().seed);
    match booking {
        Some(booking) => booking.keep_charged(own, FIRST, key, &mut decision, word),
        None => charged(own, &decision, key, word),
    }
    decision
}

/// The decision of a made single request whose limits charge it by its
/// estimate ([`admitted::charge_looking`]): `owed` is the charge it owes.
/// The load limits that hold the request are found with no step taken
/// ([`admitted::held_by`]), and the request is decided as one that is
/// sized by its estimate ([`single_sized`]): the rate limits charge it inside
/// its decision, the part of its body that its deepest holder holds to
/// their cached budgets and the rest to their uncached ones, and the
/// hold's step follows behind that charge. The request is a host's own:
/// the step is handed no asker.
///
/// A function of its own, out of line: a document whose limits state no
/// input kind runs none of it.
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
    let load_limits = admitted::held_by(own, &request.facts, &[members], loads, now);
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
    match admitted::held_by(own, facts, &sides, loads, now) {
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

/// The load limits under which a pair's first decision takes its admission
/// step inside itself, where it is handed its prefills' column
/// ([`super::pair::PairStep`]): they hold the pair's band and read the
/// tokens left to prefill ([`LoadLimits::sized`]), the ask is its call's
/// first, and the pair's own profile reads who holds the prompt at the
/// prefill phase, so its decision is handed that column on every road.
/// The pair is then sized by its estimate ([`pair_estimate`]).
///
/// `None` for every other pair. One that such load limits hold has no
/// estimate: its profile names no holder of its prefills, its pick states
/// no holding, and its send counts whole. It takes its step ahead of its
/// decision at its whole prompt, as under load limits of any other term
/// ([`pair`]).
///
/// An encode request is asked the same of the lists of its own road: its
/// pair's two, and its encoders' behind them where it states an item and
/// its load limits may read their pool ([`super::encode`]). Its prefills'
/// list is the first of them, as a pair's is.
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

/// [`pair_inside`]'s last two words, under a document one of whose load
/// limits reads the tokens left to prefill: whether the pair's own profile
/// reads who holds the prompt at the prefill phase, and whether such load
/// limits hold its band. Out of line and cold: a pair of any other
/// document runs neither. The first word stands behind the document's own
/// ([`Engine::reads_holders_at_prefill`]): the one that answers as the
/// model's lookup for every model, since the road goes on to ask its lists.
///
/// [`Engine::reads_holders_at_prefill`]: crate::engine::framework::Engine::reads_holders_at_prefill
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
    admitted::held_by(own, facts, &sides, loads, now).filter(|load_limits| load_limits.sized())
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

/// [`decode_taken`] and [`decode_kept`] under a document that states a
/// limit of tokens. The pair's booking is told as there: `kept` says that
/// the side's sessions rule keeps it from the profile. The call issued
/// the side, so the word of the pair's charge waits for the pair's next
/// word ([`Admitted::asked`]). The decode's own end trues the limits up,
/// and the prefill's last word leaves the word for that end. A call that
/// takes no decode gives the side up by name, and the word stands with
/// the chosen ones again, as the pair's part stands on its load limits again
/// ([`decode_stands_again`]).
///
/// Out of line and cold: a decode call under a document that states no
/// limit of tokens runs none of it, behind the one test of that word its
/// caller makes.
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
