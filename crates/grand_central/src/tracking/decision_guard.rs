//! The decision guard: a decision as its host holds it, from the answer to
//! the end of the request.
//!
//! A host gets a handle from its door ([`DecisionGuard::decide`]) or, with the `follower`
//! feature, over a link (`DecisionGuard::asked`). Reports go through the door
//! ([`DecisionEngine::say`]) or onto the link's session; the thread that says one is never held
//! for a decision.
//!
//! - A lease is reported once on every path: a report not owed says nothing, and a handle
//!   dropped with a report owed says it, at the instant it reads from the clock.
//! - Before a dispatch a lease ends by a release under the host's reason (a host whose client
//!   left says [`ReleaseReason::ClientGone`] before it lets the handle go); a drop says
//!   [`ReleaseReason::Abandoned`]. After a dispatch a release, a client that leaves and a drop
//!   with no outcome are each a completion of class [`TransportClass::Cancelled`].
//! - A lease books one target of its pick; a dispatch that names another moves the booking
//!   ([`DecisionGuard::take`]). A target passed over holds nothing and needs no report.
//! - A pair's prefill and decode share a lease id and are reported each. While both are issued
//!   and owe a dispatch, a release or a drop gives both up in one release.
//!
//! Under [`Constraints::decode_later`](crate::engine::view::Constraints::decode_later) the first
//! pick books the prefill alone and the decode stands chosen: after the prefill's dispatch the
//! host may pick it again ([`DecisionGuard::decide_decode`]) or send the first pick's decode, and
//! a decode still chosen ends with its prefill. Over a link the frame states it only on a session
//! welcomed on protocol 2 or a later version the hello offered (`DecisionGuard::asked`).

#[cfg(feature = "in-process")]
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
#[cfg(feature = "follower")]
use std::sync::Arc;
use std::{
    fmt,
    ops::Deref,
    time::{Duration, Instant},
};

#[cfg(feature = "follower")]
use crate::engine::decision::LimitAmount;
#[cfg(feature = "in-process")]
use crate::{
    engine::view::Session,
    tracking::placement::{KeyRead, KeyReads, Told},
};
use crate::{
    engine::{
        decision::{Decision, Target},
        decision_engine::{
            DecideOutcome, Decides, DecisionEngine, DecisionRefused, DecodeRefused, HeldDecision,
            HeldDecode, Leased, Request, RequestMaker,
        },
        view::WorkerId,
    },
    store::GatewayId,
    tracking::{
        lease::{Dispatch, Lease, LeaseId, Outcome, ReleaseReason, Said, Side, TransportClass},
        rank_credit::CompletionSlot,
    },
};
#[cfg(feature = "follower")]
use crate::{
    engine::{
        demands::Demands,
        framework::{admission::put_out::Mark, EncodeItems, EncodePlaced},
        view::Phase,
        GivenUp,
    },
    service::{
        client::{reads_demands, wire, DecisionUnavailable, Error, Kept, Link},
        proto,
    },
};

/// The three sizes a side's words state: its lease's token count and its
/// text's two lengths ([`Lease::tokens`], [`Lease::chars`] and
/// [`Lease::bytes`]).
#[derive(Clone, Copy, Default)]
struct Stated {
    tokens: u32,
    chars: u32,
    bytes: u32,
}

impl Stated {
    const fn of(lease: &Lease) -> Self {
        Self {
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
        }
    }
}

/// Where a handle's decision came from, and where its reports go.
enum Arm<D> {
    /// The engine of this process, and the gateway the decision was made for.
    Engine { door: D, gateway: GatewayId },
    /// A controller, over the host's link. Boxed: a host embeds the handle in each request's
    /// context, and a handle of its door keeps the size it has in a build with no link.
    #[cfg(feature = "follower")]
    Link(Box<Linked<D>>),
}

/// A handle's link, what its answer stated beside the decision, and what
/// a decode call over it keeps.
#[cfg(feature = "follower")]
struct Linked<D> {
    link: Link,
    /// The answer's `Decision.would_refuse`, kept as stated and read only on ask
    /// ([`DecisionGuard::would_refuse`]). Zero where the answer stated none.
    would_refuse: i32,
    /// The engine of the host that placed the request by this answer; it makes the placing call's
    /// decode request ([`DecisionGuard::hosted_by`]). None for a handle its host asked by itself.
    host: Option<D>,
    /// A decode call took the side out of its chosen state ([`DecisionGuard::decode_call`]): it is
    /// out, its answer was dropped unplaced, or it gave the side up. Its send ends it with no word.
    out: bool,
}

/// What a handle still owes its lease.
#[derive(Clone, Copy, Debug)]
enum Owed {
    /// Nothing: the lease's end was said, or the decision picked no
    /// worker.
    Nothing,
    /// A chosen decode with no booking. Its original pick can still dispatch.
    Later {
        lease: LeaseId,
        decided: Instant,
        /// The prompt's leading blocks a prefill held when the pair was placed, which the decode
        /// call states ([`DecisionGuard::keep_held_blocks`]). `0` where no call stated one.
        #[cfg(feature = "in-process")]
        held_blocks: u16,
    },
    /// A dispatch, or a release in its place: the lease stands as issued
    /// since `decided`, the decision's instant.
    Dispatch {
        lease: LeaseId,
        side: Side,
        decided: Instant,
    },
    /// A completion: the lease was dispatched to `worker` at `sent`.
    Completion {
        lease: LeaseId,
        side: Side,
        done: CompletionSlot,
        sent: Instant,
        worker: WorkerId,
    },
}

impl Owed {
    fn waits(self) -> bool {
        matches!(self, Self::Dispatch { .. } | Self::Later { .. })
    }

    /// A side that stood chosen, once its dispatch is owed: the span its
    /// dispatch says counts from the first decision. The side's lease
    /// keeps that decision's issue instant, one record a lease, and a
    /// stage dates a dispatch by the two together. Any other state stands.
    fn sent_later(self) -> Self {
        match self {
            Self::Later { lease, decided, .. } => Self::Dispatch {
                lease,
                side: Side::Decode,
                decided,
            },
            owed => owed,
        }
    }
}

/// A span in whole microseconds, saturating: how a dispatch states the
/// time since its decision, under a lease and for a send a placement owes
/// under none.
pub(super) fn micros(span: Duration) -> u32 {
    u32::try_from(span.as_micros()).unwrap_or(u32::MAX)
}

/// One decision held by its host from the answer to the end of the request.
///
/// `D` is how the host holds its door: a borrow where the handle stays in
/// its caller's frame, a shared pointer where it travels with the request.
/// A handle that asks over a link has the same type and keeps the link
/// for its reports and for its drop.
pub struct DecisionGuard<D: Deref<Target: DecisionEngine>> {
    arm: Arm<D>,
    decided: DecideOutcome,
    /// The index to name at dispatch: the first until the host takes
    /// another. After the prefill dispatch it can move for the decode.
    index: u8,
    /// The first decision stated the later decode. A decode that owes a dispatch or an end was then
    /// picked by a decode call; otherwise it was issued with its prefill.
    later: bool,
    /// What the placing call stated of its placement ([`Told`]): whether the decision's document
    /// takes an end ([`Self::take_as_told`]), and the routing key's words. Nothing where none.
    #[cfg(feature = "in-process")]
    told: Told,
    /// The three sizes the decode side's words state: the lease's own, and a decode call's from
    /// the call that picks the side. Nothing reads a single's.
    stated: Stated,
    /// The target at that index.
    target: Target,
    owed: Owed,
    /// What the handle still owes the decode side's lease of a pair.
    /// Nothing for a single.
    decode: Owed,
}

impl<D: Deref<Target: DecisionEngine>> DecisionGuard<D> {
    /// One decision of `door` for `gateway`'s `request` at `now`, on the
    /// calling thread ([`Decides::decide_under`]), held: for a request
    /// its host stated ahead.
    ///
    /// # Errors
    ///
    /// [`DecisionRefused`]: the door made no decision for the request.
    pub fn decide<'r>(
        door: D,
        gateway: GatewayId,
        request: &Request<'r>,
        now: Instant,
    ) -> Result<Self, DecisionRefused>
    where
        D::Target: Decides<Request<'r>>,
    {
        // A request stated ahead lends no list, so the crate's engine
        // answers it no place. A door that lends one of its own may: a
        // guard has nothing to hold of a place.
        let decided = door.decide_under(gateway, request, now)?;
        let (decided, _) = decided.whole().ok_or(DecisionRefused::Faulted)?;
        let later = request.constraints.decode_later;
        Ok(Self::hold(
            Arm::Engine { door, gateway },
            decided,
            later,
            now,
        ))
    }

    /// [`DecisionGuard::decide`] for a request its host makes from the world
    /// the door decides under ([`Decides::decide_under`]), where the
    /// host hands no single list of its own: the door's answer is then
    /// whole. A host that hands one asks its door itself, since a place
    /// may answer it with nothing to hold, and holds a whole answer by
    /// [`DecisionGuard::holding`].
    ///
    /// # Errors
    ///
    /// [`DecisionRefused`]: the door made no decision for the request.
    pub fn decide_under<M: RequestMaker>(
        door: D,
        gateway: GatewayId,
        maker: &M,
        now: Instant,
    ) -> Result<Self, DecisionRefused>
    where
        D::Target: Decides<M>,
    {
        let decided = door.decide_under(gateway, maker, now)?;
        let (decided, later) = decided.whole().ok_or(DecisionRefused::Faulted)?;
        Ok(Self::holding(door, gateway, decided, later, now))
    }

    /// Holds `decided`, a whole answer its host asked of `door` itself at
    /// `now` ([`Decided::Whole`](crate::engine::Decided::Whole)), with what
    /// the answer said of the later decode.
    pub fn holding(
        door: D,
        gateway: GatewayId,
        decided: DecideOutcome,
        later: bool,
        now: Instant,
    ) -> Self {
        Self::hold(Arm::Engine { door, gateway }, decided, later, now)
    }

    fn hold(arm: Arm<D>, decided: DecideOutcome, later: bool, now: Instant) -> Self {
        let first = decided
            .decision
            .pick()
            .and_then(|pick| pick.targets.first());
        let target = first.copied().unwrap_or_default();
        let owed = decided
            .lease
            .map_or(Owed::Nothing, |leased| Owed::Dispatch {
                lease: leased.lease.id,
                side: leased.lease.side,
                decided: now,
            });
        // A pair's decode side owes a dispatch of its own under the lease's
        // id, or stands chosen where the request sends its decode later.
        let decode = if let (true, Owed::Dispatch { lease, .. }) = (decided.pair(), owed) {
            if later {
                Owed::Later {
                    lease,
                    decided: now,
                    #[cfg(feature = "in-process")]
                    held_blocks: 0,
                }
            } else {
                Owed::Dispatch {
                    lease,
                    side: Side::Decode,
                    decided: now,
                }
            }
        } else {
            Owed::Nothing
        };
        // The sizes the decode side's words state until a decode call picks
        // the side: the lease's own.
        let stated = decided.lease.map(|leased| Stated::of(&leased.lease));
        let stated = stated.unwrap_or_default();
        Self {
            arm,
            decided,
            index: 0,
            later,
            #[cfg(feature = "in-process")]
            told: Told::default(),
            stated,
            target,
            owed,
            decode,
        }
    }

    /// The handle's view of its decision, as it lends it to its engine
    /// with a word and with a decode call: read before the word moves the
    /// handle. `None` for a decision that picked no worker.
    fn held(&self) -> Option<HeldDecision<'_>> {
        let leased = self.decided.lease.as_ref()?;
        Some(HeldDecision {
            decision: &self.decided.decision,
            lease: &leased.lease,
            index: self.index,
            target: &self.target,
            // Lent as the handle keeps them, with no test of the lease's
            // side: a single's answer names no decode session, its sizes are
            // the lease's own and its decode side never stands chosen.
            decode: HeldDecode {
                session: self.decided.decode_session,
                tokens: self.stated.tokens,
                chars: self.stated.chars,
                bytes: self.stated.bytes,
                chosen: matches!(self.decode, Owed::Later { .. }),
            },
        })
    }

    /// The engine's decision.
    #[must_use]
    pub fn decision(&self) -> &Decision {
        &self.decided.decision
    }

    /// Decides the pair's decode side while its prefill is dispatched and
    /// held. A pick replaces the held targets and takes the new first
    /// target. If the door sheds, the handle answers the decision it holds,
    /// the first pick's: this answer does not tell a shed from a pick.
    /// [`Self::decode_chosen`] does: `false` behind a pick, and still `true`
    /// behind a shed. A pick also moves the lease's `due` ([`Self::lease`])
    /// to the call's deadline.
    ///
    /// The decode's dispatch still says its span since the first decision:
    /// the side's lease keeps that decision's issue instant.
    ///
    /// # Errors
    ///
    /// [`DecisionRefused`] gives the reason the call made no decision. The
    /// handle keeps its current pick. The handle refuses by name, and asks
    /// no door, all that a file of leases would refuse: a single's lease
    /// and a decode issued with its prefill (not chosen), a decode side
    /// that a call picked already, that ended or that the host gave up
    /// ([`Self::released_decode`]) (the decode stands), a prefill not yet
    /// dispatched (the prefill is not held), and a pair whose two sides
    /// are owed nothing (a lease that is gone). A handle over a link is
    /// refused by those names too. Past them it is refused as not chosen,
    /// whatever its decode stands as. A decode is asked again over a link
    /// by a call that waits: the placing call's (`Placement::decode_asked`),
    /// and the own call of a handle its host asked by itself
    /// (`DecisionGuard::asked_decode`).
    pub fn decide_decode<'r>(
        &mut self,
        request: &Request<'r>,
        now: Instant,
    ) -> Result<&Decision, DecisionRefused>
    where
        D::Target: Decides<Request<'r>>,
    {
        self.decide_decode_under(request, now)
    }

    /// [`Self::decide_decode`] for a request its host makes from the world
    /// the call decides under ([`Decides::decide_decode_under`]).
    ///
    /// # Errors
    ///
    /// As [`Self::decide_decode`].
    pub fn decide_decode_under<M: RequestMaker>(
        &mut self,
        maker: &M,
        now: Instant,
    ) -> Result<&Decision, DecisionRefused>
    where
        D::Target: Decides<M>,
    {
        self.decode_decided(|door, gateway, held| {
            door.decide_decode_under(gateway, maker, held, now)
        })
    }

    /// Takes the answer `call` gets of the handle's door for the decode
    /// side of its pair's lease.
    fn decode_decided(
        &mut self,
        call: impl FnOnce(
            &D::Target,
            GatewayId,
            &HeldDecision<'_>,
        ) -> Result<DecideOutcome, DecisionRefused>,
    ) -> Result<&Decision, DecisionRefused> {
        self.decode_asked(call)?;
        Ok(self.decision())
    }

    /// Whether a decode call is in turn, and the name it is refused by
    /// where it is not.
    fn decode_turn(&self) -> Result<(), DecodeRefused> {
        let refused = Err;
        if self.decided.lease.is_none() {
            return refused(DecodeRefused::NoLease);
        }
        // Answers as a file of leases would, in its order, but for its count of issues. A decode
        // owed nothing beside a prefill still owed ended, or was given up while chosen with no
        // report owed: a file still holds that one chosen and would issue a booking nobody reports.
        match (self.decided.pair(), self.owed, self.decode) {
            (false, ..) => return refused(DecodeRefused::NotChosen),
            (true, Owed::Nothing, Owed::Nothing | Owed::Later { .. }) => {
                return refused(DecodeRefused::NoLease);
            }
            (true, _, Owed::Nothing) => return refused(DecodeRefused::DecodeStands),
            (true, _, Owed::Dispatch { .. } | Owed::Completion { .. }) => {
                return refused(if self.later {
                    DecodeRefused::DecodeStands
                } else {
                    DecodeRefused::NotChosen
                });
            }
            (true, Owed::Dispatch { .. } | Owed::Later { .. }, Owed::Later { .. }) => {
                return refused(DecodeRefused::PrefillNotHeld);
            }
            (true, Owed::Completion { .. }, Owed::Later { .. }) => {}
        }
        Ok(())
    }

    /// Asks the handle's door by `call` for the decode side of its pair's
    /// lease. A pick is taken, its first target with it, and the answer is
    /// `None`. Where the door picked nothing the handle stands as it was,
    /// and the answer is the door's own: its shed, or its queue.
    fn decode_asked(
        &mut self,
        call: impl FnOnce(
            &D::Target,
            GatewayId,
            &HeldDecision<'_>,
        ) -> Result<DecideOutcome, DecisionRefused>,
    ) -> Result<Option<Decision>, DecisionRefused> {
        let refused = |refused| Err(DecisionRefused::Decode(refused));
        self.decode_turn().map_err(DecisionRefused::Decode)?;
        let answer = match (&self.arm, self.held()) {
            (Arm::Engine { door, gateway }, Some(held)) => call(door, *gateway, &held)?,
            // The engine's own call is no link's: a handle over a link is
            // refused here by name, past the names its own turn refuses
            // it by.
            #[cfg(feature = "follower")]
            (Arm::Link(_), _) => return refused(DecodeRefused::NotChosen),
            (_, None) => return refused(DecodeRefused::NoLease),
        };
        let first = answer.decision.pick().and_then(|pick| pick.targets.first());
        if let Some((leased, target)) = answer.lease.zip(first) {
            self.decided.decision = answer.decision;
            self.decided.decode_session = answer.decode_session;
            // The call issued the side under the three sizes it stated.
            self.stated = Stated::of(&leased.lease);
            (self.index, self.target) = (0, *target);
            self.decode = self.decode.sent_later();
            if let Some(held) = &mut self.decided.lease {
                held.due = leased.due;
            }
            return Ok(None);
        }
        Ok(Some(answer.decision))
    }

    /// [`Self::decide_decode_under`] for a placement, which takes a decode itself and answers its
    /// host a shed by name ([`Placement::decode_again`](super::Placement::decode_again)). `decide`
    /// is the door's decode call as the placement asks it.
    ///
    /// `sendable` is asked of the pick's targets, best first, and the first it admits is taken
    /// ([`Self::take_decode`]): the answer is `None`. Otherwise the answer is the call's decision
    /// (the door's shed or queue, or a pick not taken), and the handle stands as before the call,
    /// its decode chosen, so its host may ask again. A pick not taken, also where `sendable`
    /// panics, has the side it issued released as [`ReleaseReason::CommitFailed`], and
    /// `stands_again` is then passed the restored handle; the panic goes on to the caller. A
    /// taken pick, a shed and a queue do not call `stands_again`.
    ///
    /// # Errors
    ///
    /// As [`Self::decide_decode`].
    #[cfg(feature = "in-process")]
    pub(crate) fn decode_placed_under(
        &mut self,
        now: Instant,
        decide: impl FnOnce(
            &D::Target,
            GatewayId,
            &HeldDecision<'_>,
        ) -> Result<DecideOutcome, DecisionRefused>,
        mut sendable: impl FnMut(&Target) -> bool,
        stands_again: impl FnOnce(&HeldDecision<'_>),
    ) -> Result<Option<Decision>, DecisionRefused> {
        let (decision, lease) = (self.decided.decision, self.decided.lease);
        let before = (self.decided.decode_session, self.stated, self.index);
        let (target, chosen) = (self.target, self.decode);
        let asked = self.decode_asked(decide)?;
        if asked.is_some() {
            return Ok(asked);
        }
        let pick = self.decided.decision.pick();
        let walked = catch_unwind(AssertUnwindSafe(|| {
            pick.and_then(|pick| pick.targets.iter().position(&mut sendable))
        }));
        let first = walked.as_ref().map_or(None, |first| *first);
        if first.and_then(|index| self.take_decode(index)).is_some() {
            return Ok(None);
        }
        self.released_decode(ReleaseReason::CommitFailed, now);
        let unsent = self.decided.decision;
        (self.decided.decision, self.decided.lease) = (decision, lease);
        (self.decided.decode_session, self.stated, self.index) = before;
        (self.target, self.decode) = (target, chosen);
        // The handle stands as before the call, and its door hears so,
        // behind the release and on both roads.
        if let Some(held) = self.held() {
            stands_again(&held);
        }
        match walked {
            Ok(_) => Ok(Some(unsent)),
            Err(panic) => resume_unwind(panic),
        }
    }

    /// Whether the pair's decode side stands chosen: its request stated a
    /// later decode ([`Constraints::decode_later`](crate::engine::view::Constraints::decode_later)),
    /// the first pick named the side and booked nothing for it, and
    /// [`Self::decide_decode`] may pick it again. `false` from that call's
    /// pick, from the side's dispatch, from the end of its prefill, and
    /// for every other handle.
    ///
    /// Over a link the same holds where the controller issued the prefill alone
    /// (`DecisionGuard::asked`), and a decode call over the link may pick it again
    /// (`DecisionGuard::asked_decode`); `false` between such a call's frame and its answer.
    #[must_use]
    pub fn decode_chosen(&self) -> bool {
        // A side a decode call over a link took out is nobody's to ask.
        #[cfg(feature = "follower")]
        if self.out() {
            return false;
        }
        matches!(self.decode, Owed::Later { .. })
    }

    /// The lease filed for a pick, the prefill side for a pair.
    /// `None` for a decision that picks no worker. A lease has one dispatch
    /// deadline: behind a decode call that picked, `due` is the call's.
    #[must_use]
    pub fn lease(&self) -> Option<&Leased> {
        self.decided.lease.as_ref()
    }

    /// Whether the handle still owes its lease a word on some side: a
    /// dispatch, an end, or the release in their place. A handle that
    /// owes nothing says nothing at its drop.
    #[must_use]
    pub(crate) fn owes(&self) -> bool {
        !matches!((self.owed, self.decode), (Owed::Nothing, Owed::Nothing))
    }

    /// Whether the handle is of a pair that asked its decode later and owes
    /// nothing on either side any more: both sides ended, or the prefill
    /// ended with the decode still chosen, which left with it. A decode's
    /// send said then meets no side.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn later_ended(&self) -> bool {
        self.later && !self.owes()
    }

    /// States what the call that places a request states of its placement
    /// in one byte ([`Told`]), and takes the target at `index` of the pick
    /// for it ([`Self::take`]): what that take answers. One word of the
    /// byte is whether the document the decision was made under takes an
    /// end: a stage of it does, a rate limit of tokens, or a count of sends
    /// under a load limit. The call states it of the document it decided
    /// under, and the split of the placement reads it
    /// ([`Self::takes_end`]). The rest is what a request of one side states
    /// of its routing key, which the placement reads ([`Self::was_told`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn take_as_told(&mut self, told: Told, index: usize) -> Option<Target> {
        self.told = told;
        self.take(index)
    }

    /// Joins the kind of source a single request's routing key came
    /// `from` to what the handle was told ([`Self::take_as_told`]): the call
    /// that places the request states it where its walk makes the
    /// placement, and reads nothing of the decision for it. The placement
    /// reads the kind with the decision's verdict where it is asked its
    /// word on the key ([`Told::key_read`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn tell_key_from(&mut self, from: KeyRead) {
        self.told = self.told.keyed(from);
    }

    /// What the call that placed the request stated of its placement
    /// ([`Self::take_as_told`], [`Self::tell_key_from`]): nothing where no
    /// call stated it.
    #[cfg(feature = "in-process")]
    #[inline]
    #[must_use]
    pub(crate) fn was_told(&self) -> Told {
        self.told
    }

    /// Whether the document the decision was made under takes an end
    /// ([`Self::take_as_told`]). A document put in force since the
    /// decision changes nothing here: a word of the handle's lease goes to
    /// the stages that stood at its issue.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn takes_end(&self) -> bool {
        self.told.takes_end()
    }

    /// Keeps the count the call that placed a pair took for its request's
    /// estimated uncached tokens: the leading blocks of the prompt that a
    /// prefill held then. The pair's decode decided again states that
    /// count ([`Self::held_blocks`]) by a call of its own, which takes no
    /// estimate: the request's own first send has moved the record since.
    /// The count stands with the decode side while that side stands chosen
    /// ([`Self::decode_chosen`]), and a handle of any other state keeps
    /// none: no decode of it is decided again.
    #[cfg(feature = "in-process")]
    pub(crate) fn keep_held_blocks(&mut self, blocks: u16) {
        if let Owed::Later { held_blocks, .. } = &mut self.decode {
            *held_blocks = blocks;
        }
    }

    /// The count kept of the call that placed the pair
    /// ([`Self::keep_held_blocks`]): `0` where that call took no estimate,
    /// and for a handle whose decode side does not stand chosen.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn held_blocks(&self) -> u16 {
        match self.decode {
            Owed::Later { held_blocks, .. } => held_blocks,
            _ => 0,
        }
    }

    /// States what the decision's placement states of its request's
    /// routing key, a side. The call that places a pair or an encode
    /// request judges its sides and states them where its walk makes the
    /// placement, and the placement reads them
    /// ([`Self::stated_key_read`]). The words stand in the byte the handle
    /// was told ([`Self::take_as_told`]), beside its word on an end.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn set_key_read(&mut self, read: KeyReads) {
        self.told = self.told.stating(read);
    }

    /// The words a call stated of the request's routing key, a side
    /// ([`Self::set_key_read`]): nothing where no call stated them, as for
    /// a single request, which states its key's source alone
    /// ([`Self::tell_key_from`]). The placement's own read answers for
    /// every request
    /// ([`Placement::key_read`](super::Placement::key_read)).
    #[cfg(feature = "in-process")]
    #[inline]
    #[must_use]
    pub(crate) fn stated_key_read(&self) -> KeyReads {
        self.told.stated()
    }

    /// The engine of this process the handle decides by. `None` for a
    /// handle over a link.
    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "follower"),
        expect(
            clippy::unnecessary_wraps,
            reason = "a handle over a link alone has no engine"
        )
    )]
    #[must_use]
    pub(crate) fn door(&self) -> Option<&D> {
        match &self.arm {
            Arm::Engine { door, .. } => Some(door),
            #[cfg(feature = "follower")]
            Arm::Link(_) => None,
        }
    }

    /// The target the handle names at its dispatch: the pick's first, or
    /// the one a take moved to. A pair's decode is in it.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn target(&self) -> &Target {
        &self.target
    }

    /// The engine door, the `(worker, dp_rank)` the handle names and its
    /// lease's id: where a guard beside it counts toward `sent.in_flight`.
    /// `None` for a handle over a link alone.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn in_flight_target(&self) -> Option<(&D, (WorkerId, u16), Option<u64>)> {
        let lease = self.lease().map(|leased| leased.lease.id.0);
        Some((self.door()?, (self.target.id, self.target.dp_rank), lease))
    }

    /// Whether the target that the handle names is a pair's: it names a
    /// decode beside its prefill.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn pairs(&self) -> bool {
        self.target.pair.is_some()
    }

    /// The pair's session under the decode phase, as the decision the
    /// handle holds states it ([`HeldDecode::session`]): the first
    /// decision's, and a decode call's own once one took a decode. A
    /// placement reads it on both sides of its decode call: where the two
    /// differ, the call read another key than the pair's first decision.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn decode_session(&self) -> Session {
        self.decided.decode_session
    }

    /// Takes the target at `index` of the pick, best first: the one the
    /// host's commit holds, which its dispatch then names. A host that
    /// takes none dispatches to the first. A take says nothing to the
    /// store: the lease holds credit on the target it booked until the
    /// dispatch names the index taken and the file moves the record.
    /// Nothing stands on a target not taken, so there is nothing
    /// to release. `None` where the pick has no target at `index`, and
    /// where no dispatch is owed any more: what was taken before stands.
    /// Before any dispatch a pair takes the target for both sides. Where
    /// its decode went out first, the prefill stays the one the decode
    /// was sent for: a target of another prefill is not taken. After the
    /// prefill's dispatch, see [`Self::take_decode`].
    pub fn take(&mut self, index: usize) -> Option<Target> {
        let Owed::Dispatch { .. } = self.owed else {
            return None;
        };
        let (taken, target) = self.target_at(index)?;
        // A decode that no longer waits names its prefill: the prefill
        // goes there.
        let settled = self.decided.pair() && !self.decode.waits();
        if settled && target.id != self.target.id {
            return None;
        }
        (self.index, self.target) = (taken, target);
        Some(target)
    }

    /// Takes the decode of target `index` after the prefill dispatch.
    /// The target must name the prefill already sent. The decode's
    /// dispatch books that target's decode worker.
    /// `None` if the target cannot be taken or the decode owes no dispatch.
    pub fn take_decode(&mut self, index: usize) -> Option<Target> {
        if matches!(self.owed, Owed::Dispatch { .. }) || !self.decode.waits() {
            return None;
        }
        let (taken, target) = self.target_at(index)?;
        if target.id != self.target.id {
            return None;
        }
        (self.index, self.target) = (taken, target);
        Some(target)
    }

    fn target_at(&self, index: usize) -> Option<(u8, Target)> {
        let taken = u8::try_from(index).ok()?;
        let pick = self.decided.decision.pick()?;
        let target = *pick.targets.as_slice().get(index)?;
        Some((taken, target))
    }

    /// Reports what the host says of `lease` where the decision was made.
    /// The door reads the side from what is said. A frame on the link
    /// names it.
    #[inline(always)]
    #[cfg_attr(
        not(feature = "follower"),
        expect(unused_variables, reason = "the link's frame alone names the side")
    )]
    fn say(&self, lease: LeaseId, side: Side, said: Said, now: Instant) {
        match &self.arm {
            // The engine is lent the handle's view of the decision, as it
            // stands before the word moves the handle.
            Arm::Engine { door, gateway } => {
                if let Some(held) = self.held() {
                    debug_assert_eq!(held.lease.id, lease, "a handle says of its own lease");
                    door.say(*gateway, &held, said, now);
                }
            }
            #[cfg(feature = "follower")]
            Arm::Link(linked) => {
                // With no session standing the report waits in the link's line.
                linked.link.queue_frame(wire::frame(lease, side, said));
            }
        }
    }

    /// Whether the dispatch of the lease's own side is still to say: the
    /// handle owes it, and [`Self::dispatched`] would say it now.
    #[cfg(feature = "in-process")]
    pub(crate) fn is_unsent(&self) -> bool {
        matches!(self.owed, Owed::Dispatch { .. })
    }

    /// The host sent the request to the target it took, at `now`: the lease is dispatched there,
    /// and no dispatch deadline ends it from here. Said once: a second call says nothing. For a
    /// pair this is the prefill's dispatch; a decode issued with it has the deadline's span from
    /// the prefill's end.
    ///
    /// A dispatch said after the deadline ended the lease books it again only while its
    /// controller's file remembers that end (120 seconds, and among its last 4,096 such ends);
    /// past either bound the request runs unbooked and its host is told nothing.
    ///
    /// Where an encode request's placement names an encoder, the encode side's dispatch is said
    /// first (`Asked::place`); a controller that hears it inside the deadline keeps the pair's
    /// lease until this call, however long the encode runs.
    pub fn dispatched(&mut self, now: Instant) {
        self.owed = self.dispatch(self.owed, self.target.id, now);
    }

    /// The host sent the decode to the target it took, at `now`. Said
    /// once, for a pair's decode side alone. A chosen side books its
    /// decode at this dispatch.
    pub fn dispatched_decode(&mut self, now: Instant) {
        // A side a decode call took out is nobody's to book: a word now could name a target of a
        // pick its host has not read, or meet a side its controller ended. Its send ends it with
        // no word, and a second half that comes behind it finds the decode sent.
        #[cfg(feature = "follower")]
        if self.out() {
            self.set_out(false);
            self.decode = Owed::Nothing;
            return;
        }
        if let Some(pair) = self.target.pair {
            self.decode = self.dispatch(self.decode.sent_later(), pair.decode_id, now);
        }
    }

    /// The request's items went out to their encoders at `now`, ahead of
    /// its pair's send: the encode side's dispatch, said over the link of
    /// a pair's lease whose prefill still owes its own. A controller's
    /// file keeps the pair's sides from here while the prefill waits: no
    /// dispatch deadline ends them, however long the encode runs. The
    /// handle owes what it owed: the prefill's dispatch, or the release
    /// its drop says.
    ///
    /// Nothing is said of a single's lease, which is dispatched under any
    /// side, nor behind the prefill's dispatch, nor by a handle of a
    /// decision made in its host's own process: no deadline runs there.
    #[cfg(feature = "follower")]
    pub(crate) fn encode_out(&self, now: Instant) {
        let (Arm::Link(_), Owed::Dispatch { lease, decided, .. }) = (&self.arm, self.owed) else {
            return;
        };
        if self.target.pair.is_none() {
            return;
        }
        let dispatch = Dispatch {
            target_index: self.index,
            side: Side::Encode,
            since_decision_micros: micros(now.saturating_duration_since(decided)),
        };
        self.say(lease, Side::Encode, Said::Dispatched(dispatch, now), now);
    }

    /// Says a dispatch and keeps the worker it named for a cancelled end. Always inlined: under a
    /// hint the body left the line where a caller grew, and every leased request paid a call.
    #[inline(always)]
    fn dispatch(&self, owed: Owed, worker: WorkerId, now: Instant) -> Owed {
        let Owed::Dispatch {
            lease,
            side,
            decided,
        } = owed
        else {
            return owed;
        };
        let dispatch = Dispatch {
            target_index: self.index,
            side,
            since_decision_micros: micros(now.saturating_duration_since(decided)),
        };
        self.say(lease, side, Said::Dispatched(dispatch, now), now);
        Owed::Completion {
            lease,
            side,
            done: CompletionSlot::swap_last(0),
            sent: now,
            worker,
        }
    }

    /// The request ended with `outcome`, as its host read it at `now`: the
    /// lease ends.
    /// A completion said with no dispatch says the dispatch first, at
    /// `now`: a request whose send failed was sent, and the engine hears a
    /// lease's events in their order. That dispatch carries the
    /// completion's instant, so a stage that times a request from its
    /// dispatch reads a span of zero for it. On a pair's handle a decode
    /// outcome ends the decode side. An encode outcome there is said to
    /// nobody: the pair's lease holds no such side and no stage hears
    /// one, so the handle says nothing and what it owes stands.
    /// Any other outcome ends the handle's own side, and a single's lease
    /// ends under any side its host names. A side's end is said once.
    pub fn completed(&mut self, outcome: &Outcome, now: Instant) {
        let pair = self.decided.pair();
        let owed = match outcome.side {
            Side::Decode if pair => {
                self.dispatched_decode(now);
                &mut self.decode
            }
            // A side the pair's lease does not hold: no file ends a side
            // for it and no stage hears it, so nothing is said.
            Side::Encode if pair => return,
            Side::Single | Side::Prefill | Side::Decode | Side::Encode => {
                self.dispatched(now);
                &mut self.owed
            }
        };
        let Owed::Completion {
            lease, side, done, ..
        } = *owed
        else {
            return;
        };
        *owed = Owed::Nothing;
        done.record_completed();
        let outcome = Outcome {
            side: if side == Side::Prefill {
                side
            } else {
                outcome.side
            },
            ..*outcome
        };
        self.say(lease, side, Said::Completed(outcome), now);
        if side == Side::Prefill && matches!(self.decode, Owed::Later { .. }) {
            self.decode = Owed::Nothing;
        }
    }

    /// Gives up every side at `now`, under `reason`, in one release if
    /// both sides of a pair are issued and still owe dispatch. A dispatched
    /// side completes as cancelled on the worker it was sent to, with the
    /// span from its dispatch to `now`. An issued side is released.
    pub fn released(&mut self, reason: ReleaseReason, now: Instant) {
        if let (Owed::Dispatch { lease, side, .. }, Owed::Dispatch { .. }) =
            (self.owed, self.decode)
        {
            self.say(lease, side, Said::Released(None, reason), now);
            self.owed = Owed::Nothing;
            self.decode = Owed::Nothing;
            return;
        }
        self.owed = self.release(self.owed, reason, now);
        self.released_decode(reason, now);
    }

    /// Gives up the decode side alone. A sent decode completes as
    /// cancelled. An issued decode is released by name under `reason`.
    /// A chosen decode has no booking and needs no report: the store still
    /// holds it chosen, and the handle takes no decode call for it from
    /// here ([`Self::decide_decode`]).
    pub fn released_decode(&mut self, reason: ReleaseReason, now: Instant) {
        self.decode = self.release(self.decode, reason, now);
    }

    /// Gives up the prefill side alone, a single's one side, as
    /// [`Self::released_decode`] gives up the decode's. A sent prefill
    /// completes as cancelled on the worker it was sent to, with the span
    /// from its dispatch to `now`. An issued prefill is released by name
    /// under `reason`. A decode that still stands chosen leaves with it,
    /// as it leaves with the prefill's end ([`Self::completed`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn released_prefill(&mut self, reason: ReleaseReason, now: Instant) {
        self.owed = self.release(self.owed, reason, now);
        if matches!(self.decode, Owed::Later { .. }) {
            self.decode = Owed::Nothing;
        }
    }

    /// Whether the prefill's last word would take the pair's decode with
    /// it: the prefill is still owed one, its end where it went out and
    /// its release where it never did, and the decode still stands chosen
    /// ([`Self::decode_chosen`]).
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn end_takes_decode(&self) -> bool {
        !matches!(self.owed, Owed::Nothing) && matches!(self.decode, Owed::Later { .. })
    }

    /// The span from `side`'s dispatch to `at`, in whole microseconds: what
    /// an end of class cancelled states of a side given up at `at`
    /// ([`Self::released`]). Zero for a side whose dispatch was not said,
    /// and for one whose end was.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn since_sent(&self, side: Side, at: Instant) -> u32 {
        let owed = match side {
            Side::Decode if self.decided.pair() => self.decode,
            _ => self.owed,
        };
        if let Owed::Completion { sent, .. } = owed {
            micros(at.saturating_duration_since(sent))
        } else {
            0
        }
    }

    fn release(&self, owed: Owed, reason: ReleaseReason, now: Instant) -> Owed {
        match owed {
            Owed::Nothing | Owed::Later { .. } => {}
            Owed::Dispatch { lease, side, .. } => {
                let released = (side != Side::Single).then_some(side);
                self.say(lease, side, Said::Released(released, reason), now);
            }
            Owed::Completion {
                lease,
                side,
                done,
                sent,
                worker,
            } => {
                done.record_completed();
                let cancelled = Outcome {
                    side,
                    served: worker,
                    duration_micros: micros(now.saturating_duration_since(sent)),
                    ..Outcome::reported(0, TransportClass::Cancelled)
                };
                self.say(lease, side, Said::Completed(cancelled), now);
            }
        }
        Owed::Nothing
    }
}

/// An ask kept behind the wait its asker gave it
/// ([`DecisionGuard::answered_keeping`]): the link's record of it, the
/// instant its frame left, and what that frame asked. Dropped unwaited, it
/// lets the ask go: the link gives a later answer back.
#[cfg(feature = "follower")]
#[derive(Debug)]
pub(crate) struct KeptAsk {
    end: Kept,
    left: Instant,
    asks: wire::Asks,
}

#[cfg(feature = "follower")]
impl KeptAsk {
    /// The instant the kept ask's frame left.
    pub(crate) const fn left(&self) -> Instant {
        self.left
    }

    /// Holds the kept ask to `left` from this call, where the time its
    /// frame states ends later: the ticket that keeps the ask has no
    /// longer, and the link takes no answer for it behind that
    /// ([`Kept::wait_at_most`]).
    pub(crate) fn held_to(&mut self, left: Duration) {
        self.end.wait_at_most(left);
    }
}

#[cfg(feature = "follower")]
impl<D: Deref<Target: DecisionEngine>> DecisionGuard<D> {
    /// One decision of the controller behind `link` for `request`, asked at `now` and held. The
    /// controller has `budget_micros` to decide, the link waits up to `budget` ([`Link::ask`]), and
    /// the handle's spans count from `now`. A target names worker and rank, not candidate position.
    ///
    /// A [later decode](crate::engine::view::Constraints::decode_later) crosses only on a session
    /// welcomed on protocol 2 or a later version the hello offered; a controller that reads it
    /// issues the prefill alone, else both sides ([`Self::decode_chosen`] tells which). A single
    /// that states it is held as a single. Ring positions cross as a routing value's own place
    /// (`wire::request`), so a host that makes its request itself asks
    /// [`Engine::states_key_place`](crate::engine::Engine::states_key_place) first. Places, stalled
    /// and held rows and the ring do not cross; `wire::emptied_by` names a shed.
    ///
    /// # Errors
    ///
    /// - [`DecisionUnavailable`] if the link has no answer or the handle cannot read it; the link
    ///   releases an unread answer's leases as late decisions.
    /// - [`DecisionUnavailable::Late`], nothing sent, for a `budget_micros` of 0, which a request
    ///   built for the door in process carries unless its host states one.
    /// - [`DecisionUnavailable::Unsent`] with [`Error::OutOfRange`], nothing sent and its host to
    ///   decide it, for a hard demand over a session not on protocol 2 or a later offered version.
    /// - Where the session changes under the ask, the link refuses the frame by its `demands`.
    pub async fn asked(
        link: &Link,
        request: &Request<'_>,
        now: Instant,
        budget: Duration,
    ) -> Result<Self, DecisionUnavailable> {
        Self::asked_naming(link, request, None, now, budget).await
    }

    /// [`Self::asked`] for a request that may name its worker. `named` is what the spec's target
    /// source answered ([`KeySources::target`](crate::document::KeySources::target)): the number,
    /// `Some(None)` for a text that is no number, and `None` for none, asked as [`Self::asked`].
    ///
    /// The frame states the number (`DecideRequest.named_worker`), read on each side whose profile
    /// is the plain hash ring. The controller counts it from 0 over its own list, among the workers
    /// this gateway can be sent to, and holds the decision to the worker it reaches or sheds with
    /// no endpoint under `target-worker`, which this handle keeps and a host answers as a decline.
    /// A single the gateway can send to no worker of the list is decided as naming none, without
    /// its session or client key. A pair's number follows the controller's `decide_named_pair`.
    /// An older controller reads none. The controller's list order and tests apply, not the host's.
    ///
    /// # Errors
    ///
    /// Those of [`Self::asked`].
    pub async fn asked_naming(
        link: &Link,
        request: &Request<'_>,
        named: Option<Option<u32>>,
        now: Instant,
        budget: Duration,
    ) -> Result<Self, DecisionUnavailable> {
        Self::sendable(link, request)?;
        let (mut asked, left_out) = wire::request(request, named);
        asked.decode_later = link.states_later(request.constraints.decode_later);
        let frame = (asked, left_out);
        Self::answered(link, frame, now, budget, &mut false, |_, _| Ok(())).await
    }

    /// [`Self::asked`] for an encode request, its pair's one request, at the prefill phase: the
    /// frame states its `items`, and `placed` takes each item's encoder from the answer in the
    /// keys' order, as [`InProcess::decide_encode_at`](crate::engine::InProcess::decide_encode_at)
    /// takes them. No lease is an encoder's. `placed` is emptied at each ask and stays empty unless
    /// a pick is read ([`EncodePlaced::encoders`]).
    ///
    /// A lent ring ([`EncodeItems::ring`]) does not cross: where the encode profile places a value
    /// by its text, the controller places a key that carries it on its own lay of that ring, and
    /// every other key by its own stage's ring. A later decode is declined under `decode-later`
    /// where the decode is held to image-taking workers or leaves part of its hard demand to its
    /// encoders (a decode asked again takes no items); the handle keeps that name, with no lease.
    ///
    /// # Errors
    ///
    /// - Those of [`Self::asked`].
    /// - [`DecisionUnavailable::Unsent`] with [`Error::OutOfRange`], nothing sent, for a request of
    ///   another phase, as the door in process refuses a side sent on its own.
    /// - An unreadable answer: its encoders are not one where it says so, else one a key or one a
    ///   chunk of keys, or it names a pair on an encoder.
    pub async fn asked_encode(
        link: &Link,
        request: &Request<'_>,
        items: EncodeItems<'_>,
        placed: &mut EncodePlaced,
        now: Instant,
        budget: Duration,
    ) -> Result<Self, DecisionUnavailable> {
        Self::asked_encode_naming(link, request, items, None, placed, now, budget).await
    }

    /// [`Self::asked_encode`] for an encode request that may name its worker: `named` as
    /// [`Self::asked_naming`] takes it, and `None` asked as [`Self::asked_encode`] asks it.
    ///
    /// The frame states one number for the pair (`DecideRequest.named_worker`); no encoder takes a
    /// number. The controller counts it as a pair's, over the two lists this gateway may take,
    /// holds the decision to the workers it reaches (or the prefill alone where the decode's side
    /// does not read it) and places each item's encoder beside them; the cases are the
    /// controller's `decide_named_pair`. A number that reaches no worker on a side, or a held
    /// decision with no endpoint for its pair, sheds the request under `target-worker` with no
    /// side: the answer has no field for it. A controller older than this read places the request
    /// by the rest of its document, over the same protocol version.
    ///
    /// # Errors
    ///
    /// Those of [`Self::asked_encode`].
    pub async fn asked_encode_naming(
        link: &Link,
        request: &Request<'_>,
        items: EncodeItems<'_>,
        named: Option<Option<u32>>,
        placed: &mut EncodePlaced,
        now: Instant,
        budget: Duration,
    ) -> Result<Self, DecisionUnavailable> {
        placed.clear();
        Self::sendable(link, request)?;
        if request.facts.phase != Phase::Prefill {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange(
                "facts.phase",
            )));
        }
        let (mut asked, left_out) = wire::encode_request(request, items, named);
        asked.decode_later = link.states_later(request.constraints.decode_later);
        let beside = |told: Option<&proto::EncodePlaced>, decision: &Decision| {
            wire::placed(told, decision, &items, placed)
        };
        Self::answered(link, (asked, left_out), now, budget, &mut false, beside).await
    }

    /// The decode call over the link for a handle its host asked by itself ([`Self::asked`]), in
    /// turn while the prefill is dispatched and held and the decode stands chosen. The frame states
    /// `request` under the lease (`DecideRequest.decode_of`); the link waits up to `budget`.
    ///
    /// - `Some(target)`: the handle is on the pick's first target that names its prefill, with the
    ///   call's decision and lease `due`; the dispatch still counts from the first decision.
    /// - `None`, decode still chosen: nothing was issued (no frame left under a zero `budget`, no
    ///   session or a refused request, or the controller refused, shed or queued it).
    /// - `None`, decode given up: the answer was lost, its pick was past the dispatch deadline or
    ///   named no target of the prefill (released by name), or the call was dropped at its wait.
    ///   The first answer's decode is then sent with no word, and no call asks the side again.
    ///
    /// # Errors
    ///
    /// - Out of turn, nothing sent: the names of [`Self::decide_decode`].
    /// - [`DecodeRefused::NotChosen`] for a handle of the door in process.
    /// - [`DecodeRefused::DecodeStands`] behind a call that gave the side up.
    pub async fn asked_decode(
        &mut self,
        request: &Request<'_>,
        now: Instant,
        budget: Duration,
    ) -> Result<Option<Target>, DecodeRefused> {
        let (link, lease) = self.decode_out()?;
        // Check for a zero wait or no session before sending. Otherwise
        // the link would report a timeout or session loss and give up the side.
        let unsent = budget.is_zero() || !link.stands() || Self::sendable(&link, request).is_err();
        let answer = if unsent {
            DecodeAnswer::NotSent
        } else {
            let (mut asked, left_out) = wire::request(request, None);
            asked.decode_of = Some(lease.0);
            DecodeAnswer::of(&link, (asked, left_out), lease, now, budget, &mut false).await
        };
        let taken = self.decode_answered(answer, Instant::now(), &mut None, |_| true)?;
        Ok(taken.then_some(self.target))
    }

    /// What a handle refuses of a request before anything is sent: a
    /// budget of 0, and a hard demand its controller would not hold
    /// ([`Self::demands_sendable`]).
    pub(crate) fn sendable(link: &Link, request: &Request<'_>) -> Result<(), DecisionUnavailable> {
        Self::sendable_stating(
            link,
            request.facts.budget_micros,
            request.constraints.demands,
        )
    }

    /// [`Self::sendable`] by the two things it reads of a request: the
    /// budget its frame would state, and its hard demands. A caller that
    /// knows both ahead of its request's making asks here, and makes
    /// nothing of a request that is refused.
    pub(crate) fn sendable_stating(
        link: &Link,
        budget_micros: u32,
        demands: Demands,
    ) -> Result<(), DecisionUnavailable> {
        if budget_micros == 0 {
            return Err(DecisionUnavailable::Late);
        }
        if demands.is_none() {
            return Ok(());
        }
        Self::demands_sendable(link)
    }

    /// Whether a request's hard demands go out in its frame. They do over
    /// a session whose welcome chose a protocol that states them. Out of
    /// line: a request that demands nothing reads none of it.
    #[cold]
    #[inline(never)]
    fn demands_sendable(link: &Link) -> Result<(), DecisionUnavailable> {
        // Before protocol 2, or on a version the hello did not offer, no demand is read; on 2 one
        // holds on every frame or ends the stream by the field's name. A build older than the
        // realtime demand drops only that one; its asker checks the worker (`Demands::realtime`).
        if !reads_demands(link.welcome().protocol) {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange(
                "constraints.demands",
            )));
        }
        Ok(())
    }

    /// The frame `asked` sent over `link` and its answer held. `beside`
    /// reads what the answer carries beside its decision. An answer that
    /// it, or the handle, cannot read has its leases released as late.
    pub(crate) async fn answered(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        now: Instant,
        budget: Duration,
        queued: &mut bool,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        // A frame that states the later decode is answered a pick under
        // the prefill's lease alone, and the decode then stands chosen.
        let asks = if asked.decode_later {
            wire::Asks::Later
        } else {
            wire::Asks::Whole
        };
        let told = link.ask_cut(asked, left_out, budget, queued).await?;
        Self::told(link, told, now, asks, beside)
    }

    /// [`Self::answered`] for a frame whose answer its asker may take
    /// behind the first of `waits`: the frame states the second, and its
    /// ask stays out that long ([`Link::ask_keeping`]). With no answer
    /// inside the first, the ask is written to `kept` beside the cause
    /// ([`KeptAsk`]): its holder waits on it again
    /// ([`Self::answered_kept`]), or drops it, which lets the ask go.
    pub(crate) async fn answered_keeping(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        now: Instant,
        waits: (Duration, Duration),
        queued: &mut bool,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
        kept: &mut Option<Box<KeptAsk>>,
    ) -> Result<Self, DecisionUnavailable> {
        // The frame's later decode, as [`Self::answered`] reads it.
        let asks = if asked.decode_later {
            wire::Asks::Later
        } else {
            wire::Asks::Whole
        };
        let mut end = None;
        let told = link
            .ask_keeping(asked, left_out, waits, &mut end, queued)
            .await;
        // The frame left at `now`: its answer is read by that instant.
        let left = now;
        *kept = end.map(|end| Box::new(KeptAsk { end, left, asks }));
        Self::told(link, told?, now, asks, beside)
    }

    /// The answer of a kept ask, waited for to the end of the time its
    /// frame states, or of the wait its holder held it to
    /// ([`KeptAsk::held_to`]), and held. It is read as that frame's, by
    /// the instant the frame left ([`Self::answered_keeping`]). No frame
    /// is sent.
    pub(crate) async fn answered_kept(
        link: &Link,
        kept: KeptAsk,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        let KeptAsk { end, left, asks } = kept;
        let told = end.wait().await?;
        Self::told(link, told, left, asks, beside)
    }

    /// The answer `told` over `link` to a frame that left at `now` and
    /// asked `asks`, held. `beside` reads what the answer carries beside
    /// its decision. An answer that it, or the handle, cannot read has its
    /// leases released as late. Each road of an ask reads its answer by
    /// this body in its own: an answered ask pays no call for a kept one.
    #[inline(always)]
    fn told(
        link: &Link,
        (told, encode): (proto::Decision, Option<proto::EncodePlaced>),
        now: Instant,
        asks: wire::Asks,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        let read = wire::decided_asking(&told, now, asks).and_then(|(decided, later)| {
            beside(encode.as_ref(), &decided.decision).map(|()| (decided, later))
        });
        match read {
            Ok((decided, later)) => Ok(Self::hold(
                Arm::Link(Box::new(Linked {
                    link: link.clone(),
                    would_refuse: told.would_refuse,
                    host: None,
                    out: false,
                })),
                decided,
                later,
                now,
            )),
            Err(unread) => {
                link.release_late(told);
                Err(DecisionUnavailable::Unsent(Error::NoDecision(
                    unread.to_string(),
                )))
            }
        }
    }

    /// The amount that a rate limit under `count-only` had no room for at
    /// the controller that decided the request, as the answer over the
    /// handle's link stated it beside its decision
    /// (`Decision.would_refuse`): the limit refused nothing, and the
    /// request went on. None where the answer stated none or an amount
    /// that this build does not know, and for a handle of the host's own
    /// engine: that engine writes the word in the cell its request lends
    /// ([`PlaceRequest::would_refuse_kept`](crate::engine::PlaceRequest::would_refuse_kept)).
    pub(crate) fn would_refuse(&self) -> Option<LimitAmount> {
        match &self.arm {
            Arm::Link(linked) => wire::limit_amount(linked.would_refuse),
            Arm::Engine { .. } => None,
        }
    }

    /// States the engine of the host that placed the request by this
    /// handle's answer: a decode call's request is made by it
    /// ([`Self::decode_call`]).
    pub(crate) fn hosted_by(&mut self, host: D) {
        if let Arm::Link(linked) = &mut self.arm {
            linked.host = Some(host);
        }
    }

    /// The wait of the request that this handle's answer placed, for a
    /// host that takes it: the mark that its controller's `Preempt` takes
    /// where the frame names the handle's lease
    /// ([`Link::waits_put_out`]). `None` for a handle of the host's own
    /// engine, for an answer that carries no lease, and where the link
    /// hands no wait.
    pub(crate) fn waits_put_out(&self) -> Option<Arc<Mark>> {
        let Arm::Link(linked) = &self.arm else {
            return None;
        };
        let leased = self.lease()?;
        linked.link.waits_put_out(leased.lease.id.0)
    }

    /// Whether a decode call over the handle's link took the decode side
    /// out of its chosen state ([`Linked::out`]): never for a handle of
    /// the host's own engine.
    fn out(&self) -> bool {
        matches!(&self.arm, Arm::Link(linked) if linked.out)
    }

    fn set_out(&mut self, out: bool) {
        if let Arm::Link(linked) = &mut self.arm {
            linked.out = out;
        }
    }

    /// The first half of a decode call over the handle's link: whether the
    /// call is in turn, as a file of leases would answer it
    /// ([`Self::decode_turn`]), and then the host's engine, the link the
    /// call goes over and the lease it names. From here the side stands
    /// chosen for nobody, until [`Self::decode_answered`] reads the call's
    /// answer: [`Self::decode_chosen`] answers `false` and a second call
    /// is refused. A send of the decode says nothing and ends the side:
    /// the first decision's decode went out, and a second half behind it
    /// is refused as a call behind the decode's send is. A prefill's last
    /// word still takes the side with it.
    ///
    /// # Errors
    ///
    /// The name a call out of turn is refused by. A handle of the host's
    /// own engine has no call over a link ([`DecodeRefused::NotChosen`]),
    /// and a handle that holds no host's engine has none here: its host
    /// asked it by itself, and its call is [`Self::asked_decode`]. A second
    /// call while one is out, or behind one that gave the side up, is
    /// refused as one past a lease's count ([`DecodeRefused::DecodeStands`]).
    pub(crate) fn decode_call(&mut self) -> Result<(D, Link, LeaseId), DecodeRefused>
    where
        D: Clone,
    {
        let Arm::Link(linked) = &self.arm else {
            return Err(DecodeRefused::NotChosen);
        };
        let Some(host) = linked.host.clone() else {
            return Err(DecodeRefused::NotChosen);
        };
        let (link, lease) = self.decode_out()?;
        Ok((host, link, lease))
    }

    /// [`Self::decode_call`] by what it needs no host's engine for: the
    /// call's turn is read, the side leaves its chosen state, and the
    /// answer is the link the call goes over and the lease it names.
    fn decode_out(&mut self) -> Result<(Link, LeaseId), DecodeRefused> {
        let Arm::Link(linked) = &self.arm else {
            return Err(DecodeRefused::NotChosen);
        };
        if linked.out {
            return Err(DecodeRefused::DecodeStands);
        }
        let link = linked.link.clone();
        self.decode_turn()?;
        let Owed::Later { lease, .. } = self.decode else {
            return Err(DecodeRefused::NotChosen);
        };
        self.set_out(true);
        Ok((link, lease))
    }

    /// The second half of a decode call over the handle's link: reads `answer` into the handle,
    /// with the call's turn read again ([`Self::decode_turn`]); `true` where a decode was taken.
    /// `gave_up` is written only at the two give-backs below, never out of turn.
    ///
    /// - [`DecodeAnswer::Kept`]: the decode stands chosen again, and its send books it.
    ///   [`DecodeAnswer::Lost`]: the side is given up with no word (a pick never read may stand).
    /// - A pick whose [`Leased::due`](crate::engine::Leased::due) is at or before `now` is released
    ///   as abandoned and given up ([`GivenUp::PastDeadline`]), whatever its targets hold.
    /// - Else the first of its targets naming the held prefill that `sendable` admits is taken;
    ///   with none, or where `sendable` panics (the panic goes on), it is released as a failed
    ///   commit and given up ([`GivenUp::NoTargetHeld`]). A side given up is not asked again.
    ///
    /// # Errors
    ///
    /// The name the call is refused by where it is out of turn now. What
    /// the answer issued is given back first, by name, as a failed commit
    /// and at any age: the turn is read ahead of the deadline.
    pub(crate) fn decode_answered(
        &mut self,
        answer: DecodeAnswer,
        now: Instant,
        gave_up: &mut Option<GivenUp>,
        mut sendable: impl FnMut(&Target) -> bool,
    ) -> Result<bool, DecodeRefused> {
        self.set_out(false);
        let give_back = |held: &Self, lease: LeaseId, reason: ReleaseReason| {
            let released = Said::Released(Some(Side::Decode), reason);
            held.say(lease, Side::Decode, released, now);
        };
        let turn = self.decode_turn();
        let (Ok(()), Owed::Later { lease, decided, .. }) = (turn, self.decode) else {
            if let DecodeAnswer::Picked(issued) = &answer {
                if let Some(leased) = issued.lease {
                    give_back(self, leased.lease.id, ReleaseReason::CommitFailed);
                }
            }
            return turn.and(Err(DecodeRefused::NotChosen));
        };
        let issued = match answer {
            DecodeAnswer::NotSent | DecodeAnswer::Kept(_) => return Ok(false),
            DecodeAnswer::Lost => None,
            DecodeAnswer::Picked(issued) => issued.lease.map(|leased| (issued, leased)),
        };
        // Given up unless a decode is taken: so it stands behind a panic.
        self.set_out(true);
        let Some((issued, leased)) = issued else {
            return Ok(false);
        };
        // A pick held past its side's dispatch deadline is not taken: its
        // controller ends such a side, and a send said from here would meet
        // none. The side stands given up, and its release says why.
        if leased.due <= now {
            give_back(self, lease, ReleaseReason::Abandoned);
            *gave_up = Some(GivenUp::PastDeadline);
            return Ok(false);
        }
        let prefill = self.target.id;
        let pick = issued.decision.pick();
        let targets = pick.map_or(&[][..], |pick| pick.targets.as_slice());
        let walked = catch_unwind(AssertUnwindSafe(|| {
            let holds = |target: &Target| target.id == prefill && sendable(target);
            targets.iter().position(holds)
        }));
        let first = walked.as_ref().map_or(None, |first| *first);
        let taken = first.and_then(|index| Some((u8::try_from(index).ok()?, *targets.get(index)?)));
        let Some((index, target)) = taken else {
            give_back(self, lease, ReleaseReason::CommitFailed);
            *gave_up = Some(GivenUp::NoTargetHeld);
            return match walked {
                Ok(_) => Ok(false),
                Err(panic) => resume_unwind(panic),
            };
        };
        self.decided.decision = issued.decision;
        self.decided.decode_session = issued.decode_session;
        // The call issued the side under the three sizes it stated.
        self.stated = Stated::of(&leased.lease);
        self.set_out(false);
        (self.index, self.target) = (index, target);
        self.decode = Owed::Dispatch {
            lease,
            side: Side::Decode,
            decided,
        };
        if let Some(held) = &mut self.decided.lease {
            held.due = leased.due;
        }
        Ok(true)
    }
}

/// A decode call's answer over a link, as the call's second half reads it
/// ([`DecisionGuard::decode_answered`]).
#[cfg(feature = "follower")]
pub(crate) enum DecodeAnswer {
    /// No frame left the host. No issue stands.
    NotSent,
    /// The controller refused the call or picked nobody. No issue stands.
    Kept(Option<Decision>),
    /// The frame left and no answer was read, or its session ended under
    /// the call: an issue may stand.
    Lost,
    /// A pick, issued under the lease the call named.
    Picked(DecideOutcome),
}

#[cfg(feature = "follower")]
impl DecodeAnswer {
    /// Sends a decode call's frame `asked` over `link` and waits for its
    /// answer, `wait` at most: the decode side of `lease`, read at `now`.
    /// An answer that cannot be read as a decode call's gives back the
    /// decode side alone, as late, and never the whole lease. Session loss
    /// gives up the side even when the frame was never queued.
    pub(crate) async fn of(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        lease: LeaseId,
        now: Instant,
        wait: Duration,
        queued: &mut bool,
    ) -> Self {
        let told = match link.ask_cut(asked, left_out, wait, queued).await {
            Ok((told, _)) => told,
            Err(DecisionUnavailable::Busy(_)) => return Self::Kept(None),
            Err(
                DecisionUnavailable::InFlight
                | DecisionUnavailable::NoCredit
                | DecisionUnavailable::Unsent(_),
            ) => return Self::NotSent,
            Err(DecisionUnavailable::Late | DecisionUnavailable::Ended) => return Self::Lost,
        };
        match wire::decided_asking(&told, now, wire::Asks::DecodeOf(lease.0)) {
            Ok((decided, _)) if decided.lease.is_some() => Self::Picked(decided),
            Ok((decided, _)) => Self::Kept(Some(decided.decision)),
            Err(_) => {
                let released = Said::Released(Some(Side::Decode), ReleaseReason::LateDecision);
                link.queue_frame(wire::frame(lease, Side::Decode, released));
                Self::Lost
            }
        }
    }
}

impl<D: Deref<Target: DecisionEngine>> Drop for DecisionGuard<D> {
    /// A handle dropped with a report owed speaks for a lease nobody
    /// spoke for, in the word of its phase that names no cause: a release
    /// as abandoned before any dispatch, a completion of class cancelled
    /// after one. A drop is handed no instant and reads the clock. A
    /// handle that owes nothing says nothing and reads no clock.
    fn drop(&mut self) {
        // The common drop: the request completed, on every side.
        if !self.owes() {
            return;
        }
        self.released(ReleaseReason::Abandoned, Instant::now());
    }
}

impl<D: Deref<Target: DecisionEngine>> fmt::Debug for DecisionGuard<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DecisionGuard")
            .field("decided", &self.decided)
            .field("index", &self.index)
            .field("owed", &self.owed)
            .field("decode", &self.decode)
            .finish_non_exhaustive()
    }
}

// The cases and their fixtures need the feature `in-process`. Its gate is an attribute of its
// own: the lints read a module of cases by its plain `cfg(test)`.
#[cfg(test)]
#[cfg(feature = "in-process")]
#[path = "../../tests/unit/tracking/decision_guard/tests/mod.rs"]
mod tests;
