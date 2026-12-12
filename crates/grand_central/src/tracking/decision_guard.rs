//! The decision guard: a decision as its host holds it, from the answer to
//! the end of the request.
//!
//! A host asks its door for a decision ([`DecisionGuard::decide`]) or, with the
//! `follower` feature, awaits one over a link (`DecisionGuard::asked`). It
//! keeps the handle while it commits a target, sends the request and reads its
//! end. Each report goes through the door ([`DecisionEngine::say`]) or onto
//! the link's session. The thread that says it is never held for a decision.
//! Whoever applies a report tells the engine that issued the lease.
//!
//! **Once.** A lease is reported once on every path. A handle knows what
//! it still owes its lease: a dispatch, a completion, or nothing. A report
//! that is not owed says nothing, and a handle dropped with a report owed
//! says it.
//!
//! **Before a dispatch** a lease ends by a release, under its host's
//! reason: the commit refused every target
//! ([`ReleaseReason::CommitFailed`]), or the client went away
//! ([`ReleaseReason::ClientGone`]). A handle dropped there knows no
//! reason: a client left, a timeout fired or an error path returned
//! early. It gives the lease up as abandoned
//! ([`ReleaseReason::Abandoned`]), the word for a lease that ends before
//! a dispatch with no cause given. The handle says that word for one
//! cause it knows too: a decode call's pick held past its side's dispatch
//! deadline, which its controller ends under the same word. A host that
//! knows its client left says so before it lets the handle go.
//!
//! **After a dispatch** a lease lives until its completion. A client that
//! leaves then is a completion of class cancelled
//! ([`TransportClass::Cancelled`]), and so are a release said then and a
//! handle dropped with no outcome.
//!
//! **The instants.** A dispatch, a completion and a release each take the
//! instant their host read, and a span is counted between two of them.
//! Reports over a link carry spans, and the controller records when it
//! reads them. A handle dropped with a report owed reads the clock for it.
//! A host can supply its own instant by reporting before drop.
//!
//! **The targets not taken.** A pick's lease books one of its targets,
//! and a dispatch that names another moves the booking there
//! ([`DecisionGuard::take`]). A target the host passes over holds nothing on
//! file: its release is the commit itself, and no report.
//!
//! A decision that picks no worker has no lease, and its handle owes
//! nothing.
//!
//! **A pair.** A pair's prefill and decode share a lease id, and the
//! handle reports each side. Before a dispatch, [`DecisionGuard::take`] takes a
//! target for both sides. After the prefill's dispatch,
//! [`DecisionGuard::take_decode`] can take another decode of that prefill.
//! [`DecisionGuard::dispatched`] says the prefill's dispatch, and
//! [`DecisionGuard::dispatched_decode`] the decode's. A completion names the
//! side that ended. A release or a drop gives up both sides in one word
//! while both are issued and still owe dispatch. A dispatched side
//! completes as cancelled, and an issued side is released by name.
//! [`DecisionGuard::released_decode`] gives up the decode alone.
//!
//! When the request sets [`Constraints::decode_later`](crate::engine::view::Constraints::decode_later),
//! its first pick names the decode targets and books the prefill alone.
//! After reporting the prefill dispatch and before reporting its end,
//! the host can call [`DecisionGuard::decide_decode`] for a fresh pick or send
//! a decode from the first pick. A decode still chosen leaves with its prefill.
//! That holds for a handle over a door in process. A handle asked over a link
//! states the field in its frame over a session of protocol 2 or later
//! (`DecisionGuard::asked`), as the placing call's own frame does
//! (`InProcess::place_asked`): the controller issues the prefill alone, and
//! the decode is booked at its send. Over a session welcomed on a version
//! the hello did not offer the frame states none, and the controller issues
//! both sides at the first ask.
//! A decode is asked again over a link by a call that waits: the placing
//! call's two halves (`Placement::decode_asked`, then `decode_placed`), and
//! the handle's own for a host that asked it by itself
//! (`DecisionGuard::asked_decode`). [`DecisionGuard::decide_decode`] is the
//! engine's own call, and answers a handle over a link that the side was
//! not chosen.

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
    /// A controller, over the host's link. The link rides behind a
    /// pointer, with what a decode call over it keeps: a host embeds the
    /// handle in each request's context, and a handle of its door is the
    /// size it has in a build with no link.
    #[cfg(feature = "follower")]
    Link(Box<Linked<D>>),
}

/// A handle's link, what its answer stated beside the decision, and what
/// a decode call over it keeps.
#[cfg(feature = "follower")]
struct Linked<D> {
    link: Link,
    /// The amount that a rate limit under `count-only` had no room for at
    /// the controller that decided the request, by the number that the
    /// link's answer stated for it (`Decision.would_refuse`). It is kept
    /// as told, and read where the handle's holder asks
    /// ([`DecisionGuard::would_refuse`]): an answer that states none pays
    /// no reading of it. Zero where the answer stated none.
    would_refuse: i32,
    /// The engine of the host that placed the request by the link's answer
    /// ([`DecisionGuard::hosted_by`]): it makes the request of the placing
    /// call's decode call. None for a handle its host asked by itself,
    /// which states its own request ([`DecisionGuard::asked_decode`]).
    host: Option<D>,
    /// A decode call took the decode side out of its chosen state
    /// ([`DecisionGuard::decode_call`]): the call is out, its answer was
    /// dropped unplaced, or its second half gave the side up
    /// ([`DecisionGuard::decode_answered`]). The side stands chosen for
    /// nobody, its prefill's last word takes it as it takes a chosen one,
    /// and its send ends it with no word.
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
        /// The leading blocks of the request's prompt that a prefill of
        /// the pair held, as the call that placed the pair counted them
        /// for the request's estimated uncached tokens
        /// ([`DecisionGuard::keep_held_blocks`]): the decode call that
        /// decides this side states them. `0` where no call stated one.
        /// The variant had the room: a handle is no larger for it.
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
    /// The first decision stated the later decode: its decode side stood
    /// chosen. A decode that owes a dispatch or an end was then picked by
    /// a decode call, and was issued with its prefill otherwise.
    later: bool,
    /// What the call that placed the request stated of its placement
    /// where it made this guard, in one byte ([`Told`]). One word is
    /// whether the document the decision was made under takes an end, for
    /// a stage, a rate limit of tokens or a load limit's count of sends
    /// ([`Self::take_as_told`]). The rest is what the decision's placement
    /// states of its request's routing key: a single request's source
    /// ([`Self::tell_key_from`]), or both sides' words as a call that
    /// judged them stated them ([`Self::set_key_read`]). Nothing where no
    /// call stated it.
    #[cfg(feature = "in-process")]
    told: Told,
    /// The three sizes the decode side's words state: the lease's own, and
    /// a decode call's from the call that picks the side. Nothing reads a
    /// single's.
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
        // The handle's own word comes first: it is the note of the pair
        // where its engine keeps no file of leases, so it answers all that
        // a file answers of a decode call, in the file's order. A single's
        // lease has no decode side. A pair whose two sides are owed
        // nothing has left the file. A decode side owed nothing beside a
        // prefill still owed has ended, or was given up while it stood
        // chosen: that one was owed no report, so a file still holds it
        // chosen and would issue it, a booking nobody reports again. A
        // decode that owes a dispatch or an end does not stand chosen: a
        // decode call picked it already, or it was issued with its
        // prefill. A decode that stands chosen is decided once its prefill
        // is held: dispatched, and not ended. A file also counts a side's
        // issues and refuses a call past the count's end. A handle holds
        // one issue of a side at a time: a placement's call that takes no
        // decode releases the side it issued before the handle asks again
        // ([`Self::decode_placed_under`]). It leaves that count to the
        // file.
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

    /// [`Self::decide_decode_under`] for a placement, which takes a decode
    /// itself and answers its host a shed by name
    /// ([`Placement::decode_again`](super::Placement::decode_again)).
    ///
    /// `decide` is the door's decode call as the placement asks it: under
    /// the document in force ([`Decides::decide_decode_under`]), or under
    /// the one held for the profile its pair named. `sendable` is asked of
    /// the targets of the call's pick, best first,
    /// and the first it admits is taken ([`Self::take_decode`]): the
    /// answer is then `None`. Otherwise the answer is the decision the
    /// call made, and the handle stands as it stood before the call, on
    /// the first decision's target with its decode chosen and booked by
    /// no stage, so its host may ask again. That decision is the door's own
    /// shed or queue, or a pick none of whose targets `sendable` admits:
    /// the side such a pick issued is released by name
    /// ([`ReleaseReason::CommitFailed`]).
    ///
    /// What stands again is the handle's own note of the pair. The engine
    /// of a gateway's own process keeps no other, and a placement is held
    /// by no other door: a door that keeps a file of leases answers a
    /// second ask by its file.
    ///
    /// What `sendable` asks can panic, a route's own rule among it. The
    /// side the call issued is then released by the same name, the handle
    /// stands as it stood before the call, and the panic goes on to the
    /// caller: a walk leaves no lease behind, and its host may still send
    /// the first decision's decode or ask again.
    ///
    /// `stands_again` is told the handle as it stands again, behind the
    /// release and its restore, on both of those roads: a door that keeps
    /// a word of a decode that stands chosen puts it back there, as the
    /// engine of a gateway's own process books the pair's part on its
    /// admission's load limits again. A call that takes its decode, and one its
    /// door sheds or queues, tell it nothing.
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
    /// A handle over a link answers the same of a decode its controller
    /// issued the prefill alone for, behind the placing call's frame or the
    /// handle's own ask (`DecisionGuard::asked`): nothing is booked for that
    /// decode until its send. A decode call may pick it again over the
    /// link: the placing call's, or the handle's own
    /// (`DecisionGuard::asked_decode`). `false` is answered between such a
    /// call's frame and its answer.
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

    /// The host sent the request to the target it took, at `now`: the
    /// lease is dispatched on that target, and no dispatch deadline ends
    /// it from here. A dispatch said after that deadline already ended
    /// the lease is counted where its controller's file still remembers
    /// the lease: for 120 seconds behind that end, and for the last 4,096
    /// such ends of the file. The file then holds the lease again, and
    /// the request is booked until its end. Past either bound the
    /// dispatch meets no lease: the request runs unbooked, and its host
    /// is told nothing. Said once: a second call says nothing.
    /// For a pair this says the prefill's dispatch. A decode side issued
    /// with that prefill stands on a controller's file from here while the
    /// prefill runs, and has the deadline's span from the prefill's end.
    ///
    /// An encode request placed by its controller's answer, where the
    /// placement names an encoder, has the encode side's dispatch said by
    /// that call (`Asked::place`, under the feature `follower`). A
    /// controller that hears it inside the lease's deadline keeps the
    /// pair's lease from there until this word, however long the encode
    /// runs. The deadline runs as for any lease where the placement names
    /// no encoder, and where that word reaches the controller behind it.
    pub fn dispatched(&mut self, now: Instant) {
        self.owed = self.dispatch(self.owed, self.target.id, now);
    }

    /// The host sent the decode to the target it took, at `now`. Said
    /// once, for a pair's decode side alone. A chosen side books its
    /// decode at this dispatch.
    pub fn dispatched_decode(&mut self, now: Instant) {
        // A side a decode call took out is nobody's to book: a word of it
        // now would name a target of a pick its host has not read, or meet
        // a side its controller has ended. Its send ends it here with no
        // word, as a chosen side's send ends its standing chosen: a
        // prefill's end behind this send is said when it comes, and a
        // second half that comes behind it finds the decode sent.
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

    /// Says a dispatch and keeps the worker it named for a cancelled end.
    /// It stands in line in its two callers: a host says a dispatch once
    /// a request. The mark takes the compiler's size bound off. Under a
    /// hint the body left the line where a caller grew, and every request
    /// with a lease paid a call and a copy of the owed word each way.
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
    /// One decision of the controller behind `link` for `request`, asked at
    /// `now` and held. The one call of a handle that waits.
    ///
    /// The request's `budget_micros` gives the controller time to decide.
    /// The link waits up to `budget` for the answer ([`Link::ask`]). The
    /// handle counts time to dispatch and the lease's span from `now`.
    /// A linked target names its worker and rank. Its position in the
    /// controller's candidate slice stays with the controller.
    ///
    /// A request that states a later decode
    /// ([`Constraints::decode_later`](crate::engine::view::Constraints::decode_later))
    /// states it in its frame (`DecideRequest.decode_later`) over a session
    /// whose welcome chose protocol 2, or a later version the link's hello
    /// offered. The controller then issues the prefill's lease alone. The
    /// handle's decode stands chosen ([`Self::decode_chosen`]), its send
    /// books it ([`Self::dispatched_decode`]), and a decode never sent
    /// leaves with its prefill under no word. Over a session welcomed on a
    /// version the hello did not offer the frame states none, and a
    /// controller that predates the word reads none: either issues both
    /// sides, and the handle holds them as issued.
    /// [`Self::decode_chosen`] tells the two answers apart, and not which
    /// of the two causes brought the second. The link tests no word of a
    /// later decode under the lock its frame is queued under, since the
    /// answer is read for either shape.
    ///
    /// The word is the host's own to state. A single request that states
    /// it is held as a single. An encode request that states it is
    /// declined under `decode-later` where its decode is held to images or
    /// a part of its demand is left to its encoders ([`Self::asked_encode`]),
    /// as the door in process declines it: its host asks it again with no
    /// such word. A handle asks its decode again over its link by
    /// [`Self::asked_decode`]: [`Self::decide_decode`] is the engine's own
    /// call.
    ///
    /// # Errors
    ///
    /// [`DecisionUnavailable`] if the link has no answer or the handle cannot
    /// read it. The link releases the leases of an unread answer as late
    /// decisions.
    ///
    /// A request whose `budget_micros` is 0 is answered
    /// [`DecisionUnavailable::Late`] before anything is sent. Over a link that
    /// budget says the request's time is spent, and the controller would
    /// answer busy at its receipt. A request built for the door in process
    /// carries that budget unless its host states one.
    ///
    /// A request that states a hard demand states it in its frame
    /// (`DecideRequest.demands`), and the controller keeps the workers that
    /// meet it. Each side of a pair is held to its role's part of the
    /// demand. Where an encode request carries items, its encoders are held
    /// to its runtime and its media's parts, and its pair to every part but
    /// the media's. With no item its pair is held as a pair's own. A request
    /// that names its worker is counted over the workers that meet it. That
    /// takes a session whose welcome chose protocol 2, or a later version
    /// the link's hello offered.
    ///
    /// A request that states a demand over a session welcomed on a version
    /// the hello did not offer is answered [`DecisionUnavailable::Unsent`]
    /// with [`Error::OutOfRange`] before anything is sent, and its host
    /// decides it itself. Its controller may read no demand, and would then
    /// pick among workers the demand rules out.
    ///
    /// A shed keeps the stage of the demand that left nobody
    /// (`Shed::emptied_by`), as the door in process names it. It keeps
    /// six names of the engine's own too. Two are of a request no binding
    /// takes (`binding`) and of one whose named worker cannot take it
    /// (`target-worker`). Two are of an encode request whose later decode
    /// is declined (`decode-later`) and of a request shed at an
    /// admission's cap (`admission`). The last two are of a request that
    /// names a profile its binding cannot take (`profile-override`) and of
    /// one that a limit of its admission refuses (`admission-limit`).
    ///
    /// Any other stage of a controller's shed
    /// reads `controller`. So do the encode pass's own stages, which name the
    /// shed of an encode request whose demand no encoder meets. `wires`
    /// and `vision` also name the controller's own shed of a gateway's
    /// reach and of an encode request's media, as they do in process.
    ///
    /// A request's places and its stalled and held rows are positions of
    /// its host's own list. They cross with no request, with a demand or
    /// without one (`Constraints::places`).
    ///
    /// Where the request stands on the ring its host lent does cross
    /// ([`RequestFacts::ring_positions`](crate::engine::RequestFacts::ring_positions)),
    /// its first 64 places. The frame's list is a routing value's own
    /// place by the wire contract's recipe, and the controller walks its
    /// own lay of that ring from the first. A host that makes its request
    /// itself states there no place of another recipe, a head's or its own
    /// ring's: it asks its document first
    /// ([`Engine::states_key_place`](crate::engine::Engine::states_key_place)),
    /// as the one call does. The ring itself crosses in no frame.
    ///
    /// Where the link's session changes under an ask, the link refuses the
    /// frame itself, by the frame's field `demands`.
    pub async fn asked(
        link: &Link,
        request: &Request<'_>,
        now: Instant,
        budget: Duration,
    ) -> Result<Self, DecisionUnavailable> {
        Self::asked_naming(link, request, None, now, budget).await
    }

    /// [`Self::asked`] for a request that may name its worker. `named` is
    /// what the spec's target source answered for the request
    /// ([`KeySources::target`](crate::document::KeySources::target)), which
    /// its host reads once, where it derives the request's keys: the
    /// number, `Some(None)` for a text that is no number, and `None` for a
    /// request that names no worker, which is asked as [`Self::asked`]
    /// asks it.
    ///
    /// The frame states the number (`DecideRequest.named_worker`). It
    /// holds a pair on each side whose profile is the plain hash ring, and
    /// a frame of one list where the profile that decides it is: under any
    /// other profile the controller decides the frame as one that states
    /// no number. The
    /// controller counts it over its own list, from 0 and in that list's
    /// order, among the workers this gateway can be sent to: by its reach
    /// and wires, its standing vetoes, and each worker's own test of being
    /// available. The decision is held to the worker the number reaches,
    /// and the answer names that worker or sheds the request with no
    /// endpoint. The frame names `target-worker` for that shed, and this
    /// handle keeps the name, as the door in process names it: a host
    /// answers a shed under it as a decline ([`Self::asked`]).
    /// Where this gateway can be sent to no worker of the list, the request
    /// is decided as one that names no worker, with neither its session
    /// key nor its client's key, and the answer is that decision's. A
    /// controller older than the field reads none, and places the request
    /// by the rest of its document.
    ///
    /// A pair's frame states the one number for its two sides. The
    /// controller counts it as this process's one call counts a pair's
    /// ([`InProcess::place`](crate::engine::InProcess::place)),
    /// by those tests of its own, on each side whose profile is the plain
    /// hash ring: the prefills this gateway can be sent to that pair with a
    /// decode it can be sent to, those with such a decode among their first
    /// partners alone where there is one, then the partners so counted of
    /// the prefill reached. The decision is held to the two workers, or to
    /// the prefill alone where the decode's side does not read the number.
    /// Where the decode's side alone is that ring, the decision counts the
    /// number among the partners of the prefill it picks. A number that
    /// reaches no worker on a side sheds the pair with no endpoint, and so
    /// does a named worker that cannot take the request after all. Where
    /// no prefill is counted, or none opens the pair, the pair is decided
    /// as one that names no worker, and keeps its keys. Where every decode
    /// is over its thresholds and the binding steers such a pool, the
    /// decode goes by load and its number is not read. An encode request
    /// states its number by [`Self::asked_encode_naming`].
    ///
    /// The host's own rule for a worker is not asked there, and the
    /// controller's list need not stand in the order of the host's own. A
    /// host that decides by itself for lack of an answer counts over its
    /// own list, by its own rule.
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
        Self::answered(link, (asked, left_out), now, budget, |_, _| Ok(())).await
    }

    /// [`Self::asked`] for an encode request, its pair's one request: the
    /// frame states its `items`, and `placed` takes each item's encoder
    /// from the answer, in the keys' order. The two are the arguments the
    /// engine's entry takes in process
    /// ([`InProcess::decide_encode_at`](crate::engine::InProcess::decide_encode_at)),
    /// and the handle is a pair's: no lease is an encoder's.
    ///
    /// `request` is at the prefill phase, as that entry asks. `placed` is
    /// emptied at each ask and stays empty unless a pick is read. A linked
    /// encoder names its worker and its rank
    /// ([`EncodePlaced::encoders`]).
    ///
    /// A ring lent for the items ([`EncodeItems::ring`]) does not cross.
    /// The controller places a key that carries its text on its own lay
    /// of that ring, by the wire contract's recipe, where its encode
    /// profile places a value by its own text. It places every other key
    /// by the ring its own stage keeps.
    ///
    /// A request that states a later decode states it as [`Self::asked`]
    /// does. Its controller declines it under `decode-later` where its
    /// decode is held to the ones that take images, or where it leaves a
    /// part of its hard demand to its encoders: a decode asked again takes
    /// no items. The handle keeps that name, and holds no lease.
    ///
    /// # Errors
    ///
    /// As [`Self::asked`]. A request of another phase is answered
    /// [`DecisionUnavailable::Unsent`] with [`Error::OutOfRange`] before
    /// anything is sent, as the door in process refuses a side sent on
    /// its own. An answer whose encoders are not one where it says so,
    /// else one a key or one a chunk of keys, or that names a pair on an
    /// encoder, is one the handle cannot read.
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

    /// [`Self::asked_encode`] for an encode request that may name its
    /// worker. `named` is what the spec's target source answered for the
    /// request, as [`Self::asked_naming`] takes it. A request that
    /// names none is asked as [`Self::asked_encode`] asks it.
    ///
    /// The frame states the one number for its pair
    /// (`DecideRequest.named_worker`). The controller counts it as it
    /// counts a pair's, over the pair's two lists as this gateway may take
    /// them: no encoder takes a number. A request with no item, whose
    /// decode is held to no images, is decided as a pair that names that
    /// worker, where a side of its binding reads the number. For any other
    /// the decision is held to the two workers the number reaches, or to
    /// the prefill alone where the decode's side does not read it, and each
    /// item's encoder is placed beside them. A number that reaches no
    /// worker on a side sheds the request with no endpoint.
    /// So does a held decision that finds no endpoint for its pair: the
    /// request goes to the worker it names or to none. What that decision
    /// answers for the request's encoders stands as it is, and so does a
    /// gap it names over the lists whole.
    ///
    /// Where the decode's side alone reads the number, a request with an
    /// item, or one whose decode is held to images, goes to the decode at
    /// its number, behind the prefill its profile picks: its decision
    /// counts the number among the decodes its encode pass admits. A
    /// number that reaches none of them sheds the request so too, for the
    /// decode's side. Under a binding that lists labels it goes on
    /// counting those decodes, whatever their labels, and takes the one it
    /// reaches only where that decode carries them. This process's one
    /// call answers each the same way where its host states no rule of its
    /// route
    /// ([`InProcess::place`](crate::engine::InProcess::place)). A
    /// controller older than this read places the request by the rest of
    /// its document, and its session tells no difference: both speak one
    /// protocol version.
    ///
    /// A shed for the worker the request names keeps the name
    /// `target-worker` here, with no side, as a pair's does
    /// ([`Self::asked_naming`]): the answer's message has no field for the
    /// side of a pair.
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
        Self::answered(link, (asked, left_out), now, budget, beside).await
    }

    /// Asks the controller for the decode side of the pair's lease, over
    /// the link the handle was asked over: the decode call of a handle its
    /// host asked by itself ([`Self::asked`]), where a handle of the door
    /// in process has [`Self::decide_decode`]. The call is in turn while
    /// the prefill is dispatched and held and the decode stands chosen
    /// ([`Self::decode_chosen`]). `request` states the request again, and
    /// the link waits up to `budget` for the answer.
    ///
    /// The frame is the one [`Self::asked`] writes of `request`, under the
    /// lease the call names (`DecideRequest.decode_of`) and with no word of
    /// a later decode. The controller reads it at the decode phase, behind
    /// the pair's held prefill, and a pick issues the side. The frame
    /// states no item and names no worker. A decode stands chosen over a
    /// session of protocol 2 or later alone, which is the session that
    /// takes the lease's word.
    ///
    /// - `Some(target)`: the call picked, and the handle is on the first of
    ///   the pick's targets that names the prefill it holds. The handle's
    ///   decision ([`Self::decision`]) is the call's, and
    ///   [`Self::take_decode`] takes another of its targets. The lease's
    ///   `due` ([`Self::lease`]) is the call's deadline, and the decode's
    ///   dispatch still says its span since the first decision.
    /// - `None`, and the decode stands chosen again: no issue stands. The
    ///   frame did not leave, or the controller refused the call, shed it
    ///   or queued it. No frame leaves under a `budget` of zero, which
    ///   could read no answer, or while no session stands. None leaves
    ///   for a request [`Self::asked`] refuses before it sends, as one
    ///   whose own budget is 0: a call that states it again sends nothing
    ///   either. The first answer's decode is sent, and its send books it.
    ///   The host may ask again first.
    /// - `None`, and the decode stands chosen no more: the side is given
    ///   up. The answer was lost or its session ended under the call, the
    ///   pick was held past its dispatch deadline at the clock's read
    ///   behind the wait, or none of its targets names the held prefill.
    ///   What the call issued is released by name. The first answer's
    ///   decode is sent with no word said of it, and no call asks the side
    ///   again.
    ///
    /// Between the frame and its answer the side stands chosen for nobody.
    /// A call dropped at its wait leaves the side given up, as a lost
    /// answer does: a pick may stand that the host never read, and the
    /// prefill's last word takes the side with it.
    ///
    /// # Errors
    ///
    /// The name a call out of turn is refused by, with nothing sent: the
    /// names of [`Self::decide_decode`]. A handle of the door in process
    /// has no call over a link ([`DecodeRefused::NotChosen`]). A call
    /// behind one that gave the side up is refused as one past a lease's
    /// count ([`DecodeRefused::DecodeStands`]).
    pub async fn asked_decode(
        &mut self,
        request: &Request<'_>,
        now: Instant,
        budget: Duration,
    ) -> Result<Option<Target>, DecodeRefused> {
        let (link, lease) = self.decode_out()?;
        // A frame that is not written did not leave: the wait is zero, no
        // session stands, or the handle sends nobody the request. A wait
        // of zero reads no answer, and the link reads a session that is
        // gone as one that ended under the call: a frame sent under either
        // could only give the side up. Both are read here first, as the
        // placing call's first half reads them.
        let unsent = budget.is_zero() || !link.stands() || Self::sendable(&link, request).is_err();
        let answer = if unsent {
            DecodeAnswer::Kept(None)
        } else {
            let (mut asked, left_out) = wire::request(request, None);
            asked.decode_of = Some(lease.0);
            DecodeAnswer::of(&link, (asked, left_out), lease, now, budget).await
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
        // A controller older than protocol 2 reads no demand, and a welcome
        // on a version the hello did not offer says nothing of it. One on
        // protocol 2 holds a demand on every frame, or ends the stream by
        // the field's name where its build reads none on that frame. So no
        // demand is dropped on the way, but one: a build older than the
        // realtime demand reads none of it, and its asker checks the
        // worker it is answered (`Demands::realtime`).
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
        beside: impl FnOnce(Option<&proto::EncodePlaced>, &Decision) -> Result<(), wire::Unread>,
    ) -> Result<Self, DecisionUnavailable> {
        // A frame that states the later decode is answered a pick under
        // the prefill's lease alone, and the decode then stands chosen.
        let asks = if asked.decode_later {
            wire::Asks::Later
        } else {
            wire::Asks::Whole
        };
        let told = link.ask_cut(asked, left_out, budget).await?;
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
        let told = link.ask_keeping(asked, left_out, waits, &mut end).await;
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

    /// The second half of a decode call over the handle's link: `answer`
    /// read into the handle, under the order a call is held to, which is
    /// read again here ([`Self::decode_turn`]).
    ///
    /// - A frame that did not leave, a refusal and a decision that picked
    ///   nobody left no issue: the decode stands chosen again on both
    ///   ends, and its send books it.
    /// - A pick: `sendable` is asked of its targets that name the prefill
    ///   the handle holds, best first, and the first it admits is taken.
    ///   The handle is then on that decode, and the answer is `true`.
    ///   Where none is admitted, the side the call issued is released by
    ///   name, which ends it in the controller's file: the side is given
    ///   up, and a send of the first decision's decode says nothing.
    /// - A pick held past its side's dispatch deadline at `now` is not
    ///   taken, whatever its targets hold: its controller ends such a
    ///   side, and a send said from here would meet none. The side the
    ///   call issued is released by name, as abandoned, and is given up
    ///   the same way. The deadline is the one the client keeps
    ///   ([`Leased::due`](crate::engine::Leased::due)): the span the
    ///   answer states, counted from the instant the call's frame was
    ///   written. Its test stands ahead of the targets' walk. A refusal
    ///   and an answer that was lost hold no lease and pass the test by.
    /// - No answer read for a frame that left, or for one whose session
    ///   ended under the call: an issue may stand under a pick the host
    ///   never read, and a send would name a target of it. The side is
    ///   given up with no word.
    ///
    /// A side given up stays out of its chosen state, as it stood between
    /// the halves: no call asks it again, and its prefill's last word
    /// takes it. Its send says nothing and ends it
    /// ([`Self::dispatched_decode`]). So a prefill's end said ahead of
    /// that send waits for it, as it waits for a chosen decode's, and one
    /// said behind it is said when it comes.
    ///
    /// What `sendable` asks can panic. The side the call issued is then
    /// released by the same name, the side stands given up, and the panic
    /// goes on to the caller.
    ///
    /// **Why, for the host.** Where a pick is given back in the call's
    /// turn, why is written to `gave_up`, the slot its caller lends:
    /// [`GivenUp::PastDeadline`] past the deadline, and
    /// [`GivenUp::NoTargetHeld`] where none of its targets is admitted.
    /// It is written at those two give-backs and at no other place. A
    /// call out of turn writes none, though what its answer issued is
    /// given back, and neither does an answer kept or an answer lost.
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
            DecodeAnswer::Kept(_) => return Ok(false),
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
    /// No issue stands: the frame did not leave, the controller refused
    /// the call, or its decision picked nobody and is kept here.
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
    /// decode side alone, as late, and never the whole lease. Where the
    /// link cannot say whether the frame left, it is read as one that
    /// left: a session that ended under the call, ahead of the frame's
    /// queueing or behind it.
    pub(crate) async fn of(
        link: &Link,
        (asked, left_out): (proto::DecideRequest, usize),
        lease: LeaseId,
        now: Instant,
        wait: Duration,
    ) -> Self {
        let told = match link.ask_cut(asked, left_out, wait).await {
            Ok((told, _)) => told,
            Err(
                DecisionUnavailable::Busy(_)
                | DecisionUnavailable::InFlight
                | DecisionUnavailable::NoCredit
                | DecisionUnavailable::Unsent(_),
            ) => return Self::Kept(None),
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

// The engine over worker lists stands under the feature `in-process`: the
// cases that hold a guard over it need the feature, and so does every
// fixture they share. The feature's gate is an attribute of its own: the
// lints read a module of cases by its plain `cfg(test)`.
#[cfg(test)]
#[cfg(feature = "in-process")]
#[path = "../../tests/unit/tracking/decision_guard/tests/mod.rs"]
mod tests;
