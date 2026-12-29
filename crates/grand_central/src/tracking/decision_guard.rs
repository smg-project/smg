//! A decision as its host holds it, from the answer to the end of the request. A lease is reported
//! once on every path, and a handle dropped with a report owed says it. Before a dispatch a drop
//! says [`ReleaseReason::Abandoned`], so a host whose client left releases with
//! [`ReleaseReason::ClientGone`] before it lets the handle go.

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
use crate::engine::{decision::LimitAmount, RefusalBlock};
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
    tracking::lease::{
        Dispatch, Lease, LeaseId, Outcome, ReleaseReason, Said, Side, TransportClass,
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
        client::{
            reads_demands, wire, DecisionUnavailable, DeferredClose, Error, Kept, Link, SessionGone,
        },
        proto,
    },
};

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

enum Arm<D> {
    /// The engine of this process, and the gateway the decision was made for.
    Engine { door: D, gateway: GatewayId },
    /// A controller, over the host's link. Boxed: a host embeds the handle in each request's
    /// context, and a handle of its door keeps the size it has in a build with no link.
    #[cfg(feature = "follower")]
    Link(Box<Linked<D>>),
}

#[cfg(feature = "follower")]
struct Linked<D> {
    link: Link,
    /// Zero where the answer stated none.
    would_refuse: i32,
    refusal: Option<RefusalBlock>,
    session: u64,
    decode_session: Option<u64>,
    host: Option<D>,
    out: bool,
}

#[derive(Clone, Copy, Debug)]
enum Owed {
    Nothing,
    Later {
        lease: LeaseId,
        decided: Instant,
        /// `0` where no call stated one.
        #[cfg(feature = "in-process")]
        held_tokens: u32,
    },
    Dispatch {
        lease: LeaseId,
        side: Side,
        decided: Instant,
    },
    Completion {
        lease: LeaseId,
        side: Side,
        sent: Instant,
        worker: WorkerId,
    },
}

impl Owed {
    fn waits(self) -> bool {
        matches!(self, Self::Dispatch { .. } | Self::Later { .. })
    }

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

pub(super) fn micros(span: Duration) -> u32 {
    u32::try_from(span.as_micros()).unwrap_or(u32::MAX)
}

/// One decision held by its host from the answer to the end of the request.
pub struct DecisionGuard<D: Deref<Target: DecisionEngine>> {
    arm: Arm<D>,
    decided: DecideOutcome,
    index: u8,
    later: bool,
    #[cfg(feature = "in-process")]
    told: Told,
    stated: Stated,
    target: Target,
    owed: Owed,
    decode: Owed,
}

impl<D: Deref<Target: DecisionEngine>> DecisionGuard<D> {
    /// Asks `door`, on the calling thread, to decide `gateway`'s `request` at `now`, and holds the
    /// decision until the request ends.
    pub fn decide<'r>(
        door: D,
        gateway: GatewayId,
        request: &Request<'r>,
        now: Instant,
    ) -> Result<Self, DecisionRefused>
    where
        D::Target: Decides<Request<'r>>,
    {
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

    /// [`DecisionGuard::decide`] for a request that `maker` builds from the world the door decides
    /// under ([`Decides::decide_under`]).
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

    /// Holds `decided`, a whole answer the host got from `door` at `now`; `later` says whether the
    /// answer leaves the decode for later.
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
        let decode = if let (true, Owed::Dispatch { lease, .. }) = (decided.pair(), owed) {
            if later {
                Owed::Later {
                    lease,
                    decided: now,
                    #[cfg(feature = "in-process")]
                    held_tokens: 0,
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

    fn held(&self) -> Option<HeldDecision<'_>> {
        let leased = self.decided.lease.as_ref()?;
        Some(HeldDecision {
            decision: &self.decided.decision,
            lease: &leased.lease,
            index: self.index,
            target: &self.target,
            decode: HeldDecode {
                session: self.decided.decode_session,
                tokens: self.stated.tokens,
                chars: self.stated.chars,
                bytes: self.stated.bytes,
                chosen: matches!(self.decode, Owed::Later { .. }),
            },
        })
    }

    #[must_use]
    pub fn decision(&self) -> &Decision {
        &self.decided.decision
    }

    /// If the door sheds, the handle answers the first pick's decision: this answer does not tell a
    /// shed from a pick, but [`Self::decode_chosen`] does (`true` behind a shed).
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

    /// [`Self::decide_decode`] for a request its host makes from the world the call decides under
    /// ([`Decides::decide_decode_under`]).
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

    fn decode_turn(&self) -> Result<(), DecodeRefused> {
        let refused = Err;
        if self.decided.lease.is_none() {
            return refused(DecodeRefused::NoLease);
        }
        // Refuses as a file of leases would, in its order. A decode owed nothing beside a prefill
        // still owed ended, or was given up chosen with no report owed: a file holding it chosen
        // would issue a booking nobody reports.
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
            #[cfg(feature = "follower")]
            (Arm::Link(_), _) => return refused(DecodeRefused::NotChosen),
            (_, None) => return refused(DecodeRefused::NoLease),
        };
        let first = answer.decision.pick().and_then(|pick| pick.targets.first());
        if let Some((leased, target)) = answer.lease.zip(first) {
            let mut decision = answer.decision;
            // Only target 0 credited cached tokens at prefill dispatch; preserve that overlap for
            // prefill send-end accounting across the decode pick replacement.
            let target_index = self
                .decided
                .lease
                .as_ref()
                .map(|held| held.lease.target_index);
            if let (Some(0), Some(prev), Decision::Pick(pick)) =
                (target_index, self.decided.decision.pick(), &mut decision)
            {
                pick.targets.keep_overlap(prev.overlap());
            }
            self.decided.decision = decision;
            self.decided.decode_session = answer.decode_session;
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

    /// A pick not taken, also where `sendable` panics, hands the rejected decode to `stands_again`
    /// and restores the handle; the panic goes on to the caller.
    #[cfg(feature = "in-process")]
    pub(crate) fn decode_placed_under(
        &mut self,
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
        let unsent = self.decided.decision;
        let recovered = catch_unwind(AssertUnwindSafe(|| {
            if let Some(held) = self.held() {
                stands_again(&held);
            }
        }));
        (self.decided.decision, self.decided.lease) = (decision, lease);
        (self.decided.decode_session, self.stated, self.index) = before;
        (self.target, self.decode) = (target, chosen);
        if let Err(panic) = recovered {
            resume_unwind(panic);
        }
        match walked {
            Ok(_) => Ok(Some(unsent)),
            Err(panic) => resume_unwind(panic),
        }
    }

    /// Whether a pair's decode is still to be picked by [`Self::decide_decode`]: its request asked
    /// for a later decode and the first pick booked none.
    #[must_use]
    pub fn decode_chosen(&self) -> bool {
        #[cfg(feature = "follower")]
        if self.out() {
            return false;
        }
        matches!(self.decode, Owed::Later { .. })
    }

    /// The lease filed for the pick (for a pair, its prefill side's); `None` where none was filed.
    #[must_use]
    pub fn lease(&self) -> Option<&Leased> {
        self.decided.lease.as_ref()
    }

    #[must_use]
    pub(crate) fn owes(&self) -> bool {
        !matches!((self.owed, self.decode), (Owed::Nothing, Owed::Nothing))
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn later_ended(&self) -> bool {
        self.later && !self.owes()
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn take_as_told(&mut self, told: Told, index: usize) -> Option<Target> {
        self.told = told;
        self.take(index)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn tell_key_from(&mut self, from: KeyRead) {
        self.told = self.told.keyed(from);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    #[must_use]
    pub(crate) fn was_told(&self) -> Told {
        self.told
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn takes_end(&self) -> bool {
        self.told.takes_end()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn keep_held_tokens(&mut self, tokens: u32) {
        if let Owed::Later { held_tokens, .. } = &mut self.decode {
            *held_tokens = tokens;
        }
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn held_tokens(&self) -> u32 {
        match self.decode {
            Owed::Later { held_tokens, .. } => held_tokens,
            _ => 0,
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn set_key_read(&mut self, read: KeyReads) {
        self.told = self.told.stating(read);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    #[must_use]
    pub(crate) fn stated_key_read(&self) -> KeyReads {
        self.told.stated()
    }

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

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn target(&self) -> &Target {
        &self.target
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn in_flight_target(&self) -> Option<(&D, (WorkerId, u16), Option<u64>)> {
        let lease = self.lease().map(|leased| leased.lease.id.0);
        Some((self.door()?, (self.target.id, self.target.dp_rank), lease))
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn pairs(&self) -> bool {
        self.target.pair.is_some()
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn decode_session(&self) -> Session {
        self.decided.decode_session
    }

    /// A take says nothing to the store: the lease holds credit on its booked target until the
    /// dispatch names the taken index, so a target not taken has nothing to release.
    pub fn take(&mut self, index: usize) -> Option<Target> {
        let Owed::Dispatch { .. } = self.owed else {
            return None;
        };
        let (taken, target) = self.target_at(index)?;
        let settled = self.decided.pair() && !self.decode.waits();
        if settled && target.id != self.target.id {
            return None;
        }
        (self.index, self.target) = (taken, target);
        Some(target)
    }

    /// Takes the decode of target `index` after the prefill dispatch; `None` where no decode waits
    /// or the target cannot take it.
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

    #[cfg(all(feature = "in-process", feature = "follower"))]
    fn say_deferred(
        &self,
        lease: LeaseId,
        side: Side,
        said: Said,
        now: Instant,
    ) -> Option<DeferredClose> {
        match &self.arm {
            Arm::Engine { door, gateway } => {
                if let Some(held) = self.held() {
                    debug_assert_eq!(held.lease.id, lease, "a handle says of its own lease");
                    door.say(*gateway, &held, said, now);
                }
                None
            }
            Arm::Link(linked) => linked
                .link
                .queue_frame_deferred(wire::frame(lease, side, said)),
        }
    }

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
                linked.link.queue_frame(wire::frame(lease, side, said));
            }
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn is_unsent(&self) -> bool {
        matches!(self.owed, Owed::Dispatch { .. })
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "follower"),
        expect(
            clippy::unused_self,
            reason = "only a remote controller's lease carries a dispatch deadline"
        )
    )]
    pub(super) fn dispatch_deadline(&self) -> Option<Instant> {
        #[cfg(feature = "follower")]
        if matches!(self.arm, Arm::Link(_)) && self.owed.waits() {
            return self.decided.lease.as_ref().map(|leased| leased.due);
        }
        None
    }

    #[cfg(feature = "follower")]
    fn try_dispatch(
        &self,
        owed: Owed,
        worker: WorkerId,
        expected: u64,
        decode: bool,
        now: Instant,
    ) -> Result<Owed, (SessionGone, Option<DeferredClose>)> {
        let Owed::Dispatch {
            lease,
            side,
            decided,
        } = owed
        else {
            return Ok(owed);
        };
        let Arm::Link(linked) = &self.arm else {
            return Ok(self.dispatch(owed, worker, now));
        };
        let session = if decode {
            linked.decode_session.unwrap_or(linked.session)
        } else {
            linked.session
        };
        if session != expected {
            return Err((SessionGone::Changed, None));
        }
        let dispatch = Dispatch {
            target_index: self.index,
            side,
            since_decision_micros: micros(now.saturating_duration_since(decided)),
        };
        linked.link.queue_dispatched_on_session_deferred(
            expected,
            wire::frame(lease, side, Said::Dispatched(dispatch, now)),
        )?;
        Ok(Owed::Completion {
            lease,
            side,
            sent: now,
            worker,
        })
    }

    /// Like [`Self::dispatched`], rejecting remote dispatches unless `expected` still stands.
    #[cfg(feature = "follower")]
    pub(super) fn try_dispatched_on_session(
        &mut self,
        expected: u64,
        now: Instant,
    ) -> Result<(), (SessionGone, Option<DeferredClose>)> {
        if matches!(self.owed, Owed::Dispatch { .. }) {
            self.owed = self.try_dispatch(self.owed, self.target.id, expected, false, now)?;
            if let Some(leased) = &mut self.decided.lease {
                leased.lease.target_index = self.index;
            }
        }
        Ok(())
    }

    /// Like [`Self::dispatched_decode`], rejecting remote dispatches unless `expected` still stands.
    #[cfg(feature = "follower")]
    pub(super) fn try_dispatched_decode_on_session(
        &mut self,
        expected: u64,
        now: Instant,
    ) -> Result<(), (SessionGone, Option<DeferredClose>)> {
        if self.out() {
            self.set_out(false);
            self.decode = Owed::Nothing;
            return Ok(());
        }
        if let Some(pair) = self.target.pair {
            self.decode = self.try_dispatch(
                self.decode.sent_later(),
                pair.decode_id,
                expected,
                true,
                now,
            )?;
        }
        Ok(())
    }

    /// A dispatch said after the deadline ended the lease books it again only while the
    /// controller's file remembers that end (`REMEMBERED_FOR`, among its last `REMEMBERED` ends).
    pub fn dispatched(&mut self, now: Instant) {
        if matches!(self.owed, Owed::Dispatch { .. }) {
            self.owed = self.dispatch(self.owed, self.target.id, now);
            if let Some(leased) = &mut self.decided.lease {
                leased.lease.target_index = self.index;
            }
        }
    }

    /// The host sent the decode to the target it took, at `now`.
    pub fn dispatched_decode(&mut self, now: Instant) {
        // A side a decode call took out is nobody's to book: a word now could name a pick its host
        // has not read, or meet a side its controller ended.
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
            sent: now,
            worker,
        }
    }

    /// A completion said with no dispatch says the dispatch first, at `now`, since the engine hears
    /// a lease's events in order; a pair's encode outcome is said to nobody.
    pub fn completed(&mut self, outcome: &Outcome, now: Instant) {
        let pair = self.decided.pair();
        let owed = match outcome.side {
            Side::Decode if pair => {
                self.dispatched_decode(now);
                &mut self.decode
            }
            Side::Encode if pair => return,
            Side::Single | Side::Prefill | Side::Decode | Side::Encode => {
                self.dispatched(now);
                &mut self.owed
            }
        };
        let Owed::Completion { lease, side, .. } = *owed else {
            return;
        };
        *owed = Owed::Nothing;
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

    /// Gives up every side at `now`, under `reason`, in one release if both sides of a pair are
    /// issued and still owe dispatch.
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

    /// Gives up the decode side alone.
    pub fn released_decode(&mut self, reason: ReleaseReason, now: Instant) {
        self.decode = self.release(self.decode, reason, now);
    }

    #[cfg(all(feature = "in-process", feature = "follower"))]
    pub(super) fn completed_prefill_deferred(
        &mut self,
        outcome: &Outcome,
        now: Instant,
    ) -> Option<DeferredClose> {
        let mut teardown = None;
        if let Owed::Dispatch {
            lease,
            side,
            decided,
        } = self.owed
        {
            let dispatch = Dispatch {
                target_index: self.index,
                side,
                since_decision_micros: micros(now.saturating_duration_since(decided)),
            };
            teardown = self.say_deferred(lease, side, Said::Dispatched(dispatch, now), now);
            self.owed = Owed::Completion {
                lease,
                side,
                sent: now,
                worker: self.target.id,
            };
            if let Some(leased) = &mut self.decided.lease {
                leased.lease.target_index = self.index;
            }
        }
        let Owed::Completion { lease, side, .. } = self.owed else {
            return teardown;
        };
        self.owed = Owed::Nothing;
        let outcome = Outcome {
            side: if side == Side::Prefill {
                side
            } else {
                outcome.side
            },
            ..*outcome
        };
        let end_teardown = self.say_deferred(lease, side, Said::Completed(outcome), now);
        if side == Side::Prefill && matches!(self.decode, Owed::Later { .. }) {
            self.decode = Owed::Nothing;
        }
        teardown.or(end_teardown)
    }

    #[cfg(all(feature = "in-process", feature = "follower"))]
    pub(super) fn released_prefill_deferred(
        &mut self,
        reason: ReleaseReason,
        now: Instant,
    ) -> Option<DeferredClose> {
        let owed = std::mem::replace(&mut self.owed, Owed::Nothing);
        let teardown = match owed {
            Owed::Nothing | Owed::Later { .. } => None,
            Owed::Dispatch { lease, side, .. } => {
                let released = (side != Side::Single).then_some(side);
                self.say_deferred(lease, side, Said::Released(released, reason), now)
            }
            Owed::Completion {
                lease,
                side,
                sent,
                worker,
            } => {
                let cancelled = Outcome {
                    side,
                    served: worker,
                    duration_micros: micros(now.saturating_duration_since(sent)),
                    ..Outcome::reported(0, TransportClass::Cancelled)
                };
                self.say_deferred(lease, side, Said::Completed(cancelled), now)
            }
        };
        if matches!(self.decode, Owed::Later { .. }) {
            self.decode = Owed::Nothing;
        }
        teardown
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn released_prefill(&mut self, reason: ReleaseReason, now: Instant) {
        self.owed = self.release(self.owed, reason, now);
        if matches!(self.decode, Owed::Later { .. }) {
            self.decode = Owed::Nothing;
        }
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn end_takes_decode(&self) -> bool {
        !matches!(self.owed, Owed::Nothing) && matches!(self.decode, Owed::Later { .. })
    }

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
                sent,
                worker,
            } => {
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

#[cfg(feature = "follower")]
#[derive(Debug)]
pub(crate) struct KeptAsk {
    end: Kept,
    left: Instant,
    asks: wire::Asks,
}

#[cfg(feature = "follower")]
impl KeptAsk {
    pub(crate) const fn left(&self) -> Instant {
        self.left
    }

    pub(crate) fn held_to(&mut self, left: Duration) {
        self.end.wait_at_most(left);
    }
}

#[cfg(feature = "follower")]
impl<D: Deref<Target: DecisionEngine>> DecisionGuard<D> {
    /// One decision of the controller behind `link` for `request`, asked at `now` and held.
    pub async fn asked(
        link: &Link,
        request: &Request<'_>,
        now: Instant,
        budget: Duration,
    ) -> Result<Self, DecisionUnavailable> {
        Self::asked_naming(link, request, None, now, budget).await
    }

    /// [`Self::asked`] for a request that may name its worker.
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

    /// [`Self::asked`] for an encode request at the prefill phase: the frame states `items`, and
    /// `placed` gets each item's encoder from the answer, in the keys' order.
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

    /// Asks the controller over the link for the decode of a handle from [`Self::asked`]; call it
    /// while the prefill is dispatched and held and the decode stands chosen.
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

    pub(crate) fn sendable(link: &Link, request: &Request<'_>) -> Result<(), DecisionUnavailable> {
        Self::sendable_stating(
            link,
            request.facts.budget_micros,
            request.constraints.demands,
        )
    }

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

    #[cold]
    #[inline(never)]
    fn demands_sendable(link: &Link) -> Result<(), DecisionUnavailable> {
        // Before protocol 2, or on a version the hello did not offer, no demand is read; on 2 one
        // holds on every frame or ends the stream by the field's name.
        if !reads_demands(link.welcome().protocol) {
            return Err(DecisionUnavailable::Unsent(Error::OutOfRange(
                "constraints.demands",
            )));
        }
        Ok(())
    }

    pub(crate) async fn answered(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        now: Instant,
        budget: Duration,
        queued: &mut bool,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        let asks = if asked.decode_later {
            wire::Asks::Later
        } else {
            wire::Asks::Whole
        };
        let told = link.ask_cut(asked, left_out, budget, queued).await?;
        Self::told(link, told, now, asks, beside)
    }

    pub(crate) async fn answered_keeping(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        now: Instant,
        waits: (Duration, Duration),
        queued: &mut bool,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
        kept: &mut Option<Box<KeptAsk>>,
    ) -> Result<Self, DecisionUnavailable> {
        let asks = if asked.decode_later {
            wire::Asks::Later
        } else {
            wire::Asks::Whole
        };
        let mut end = None;
        let told = link
            .ask_keeping(asked, left_out, waits, &mut end, queued)
            .await;
        let left = now;
        *kept = end.map(|end| Box::new(KeptAsk { end, left, asks }));
        Self::told(link, told?, now, asks, beside)
    }

    pub(crate) async fn answered_kept(
        link: &Link,
        kept: KeptAsk,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        let KeptAsk { end, left, asks } = kept;
        let told = end.wait().await?;
        Self::told(link, told, left, asks, beside)
    }

    #[inline(always)]
    fn told(
        link: &Link,
        (told, encode, session): (proto::Decision, Option<proto::EncodePlaced>, u64),
        now: Instant,
        asks: wire::Asks,
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        let read = wire::decided_asking(&told, now, asks).and_then(|(decided, later, refusal)| {
            beside(encode.as_ref(), &decided.decision).map(|()| (decided, later, refusal))
        });
        match read {
            Ok((decided, later, refusal)) => Ok(Self::hold(
                Arm::Link(Box::new(Linked {
                    link: link.clone(),
                    would_refuse: told.would_refuse,
                    refusal,
                    session,
                    decode_session: None,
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

    pub(crate) fn session(&self) -> Option<u64> {
        match &self.arm {
            Arm::Link(linked) => Some(linked.session),
            Arm::Engine { .. } => None,
        }
    }

    pub(crate) fn would_refuse(&self) -> Option<LimitAmount> {
        match &self.arm {
            Arm::Link(linked) => wire::limit_amount(linked.would_refuse),
            Arm::Engine { .. } => None,
        }
    }

    pub(crate) fn refusal_block(&self) -> Option<RefusalBlock> {
        match &self.arm {
            Arm::Link(linked) => linked.refusal.clone(),
            Arm::Engine { .. } => None,
        }
    }

    pub(crate) fn hosted_by(&mut self, host: D) {
        if let Arm::Link(linked) = &mut self.arm {
            linked.host = Some(host);
        }
    }

    pub(crate) fn waits_put_out(&self) -> Option<Arc<Mark>> {
        let Arm::Link(linked) = &self.arm else {
            return None;
        };
        let leased = self.lease()?;
        linked.link.waits_put_out(leased.lease.id.0)
    }

    fn out(&self) -> bool {
        matches!(&self.arm, Arm::Link(linked) if linked.out)
    }

    fn set_out(&mut self, out: bool) {
        if let Arm::Link(linked) = &mut self.arm {
            linked.out = out;
        }
    }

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
            if let DecodeAnswer::Picked(issued, _) = &answer {
                if let Some(leased) = issued.lease {
                    give_back(self, leased.lease.id, ReleaseReason::CommitFailed);
                }
            }
            return turn.and(Err(DecodeRefused::NotChosen));
        };
        let issued = match answer {
            DecodeAnswer::NotSent | DecodeAnswer::Kept(_) => return Ok(false),
            DecodeAnswer::Lost => None,
            DecodeAnswer::Picked(issued, session) => {
                issued.lease.map(|leased| (issued, leased, session))
            }
        };
        // Given up unless a decode is taken: so it stands behind a panic.
        self.set_out(true);
        let Some((issued, leased, session)) = issued else {
            return Ok(false);
        };
        // A pick held past its side's dispatch deadline is not taken: its controller ends such a
        // side, and a send said from here would meet none.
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
        if let Arm::Link(linked) = &mut self.arm {
            linked.decode_session = Some(session);
        }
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

#[cfg(feature = "follower")]
pub(crate) enum DecodeAnswer {
    NotSent,
    Kept(Option<(Decision, Option<RefusalBlock>)>),
    Lost,
    Picked(DecideOutcome, u64),
}

#[cfg(feature = "follower")]
impl DecodeAnswer {
    pub(crate) async fn of(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        lease: LeaseId,
        now: Instant,
        wait: Duration,
        queued: &mut bool,
    ) -> Self {
        let (told, _, session) = match link.ask_cut(asked, left_out, wait, queued).await {
            Ok(ok) => ok,
            Err(DecisionUnavailable::Busy(_)) => return Self::Kept(None),
            Err(
                DecisionUnavailable::InFlight
                | DecisionUnavailable::NoCredit
                | DecisionUnavailable::Unsent(_),
            ) => return Self::NotSent,
            Err(DecisionUnavailable::Late | DecisionUnavailable::Ended) => return Self::Lost,
        };
        match wire::decided_asking(&told, now, wire::Asks::DecodeOf(lease.0)) {
            Ok((decided, _, _)) if decided.lease.is_some() => Self::Picked(decided, session),
            Ok((decided, _, refusal)) => Self::Kept(Some((decided.decision, refusal))),
            Err(_) => {
                let released = Said::Released(Some(Side::Decode), ReleaseReason::LateDecision);
                link.queue_frame(wire::frame(lease, Side::Decode, released));
                Self::Lost
            }
        }
    }
}

impl<D: Deref<Target: DecisionEngine>> Drop for DecisionGuard<D> {
    fn drop(&mut self) {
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

// Its gate is an attribute of its own: the lints read a module of cases by its plain `cfg(test)`.
#[cfg(test)]
#[cfg(feature = "in-process")]
#[path = "../../tests/unit/tracking/decision_guard/tests/mod.rs"]
mod tests;
