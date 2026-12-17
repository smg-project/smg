//! The leases store: every issued decision, per gateway, with the term of
//! the leader that issued it (design 6; 10.1, the leases row and the terms).

use std::{mem, time::Instant};

use crate::{
    engine::{
        decision::{
            Decision, DecodePlacing, LiftedVeto, Overlap, Pair, Pick, Survivors, Target, Targets,
            Trace, MAX_TARGETS, TRACE_TOP,
        },
        decision_engine::{HeldDecision, HeldDecode},
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{Session, WorkerId},
    },
    store::GatewayId,
    tracking::lease::{Lease, ReleaseReason, Said, Side},
};

/// The state of a single's lease or of one side of a pair's lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LeaseState {
    /// Decided, not yet dispatched; the dispatch deadline bounds this.
    Issued,
    /// Dispatched to its target at `at`.
    Dispatched {
        at: Instant,
    },
    Completed,
    Released(ReleaseReason),
    /// A pair's decode targets before issue. The side books no count and
    /// has no dispatch deadline. A lease record's own state is never chosen.
    Chosen,
}

impl LeaseState {
    /// Whether the decode side holds a choice that has yet to be issued or
    /// dispatched.
    pub const fn is_chosen(self) -> bool {
        matches!(self, Self::Chosen)
    }

    /// Whether a frame still moves a lease that stands so: issued or
    /// dispatched.
    pub const fn is_live(self) -> bool {
        matches!(self, Self::Issued | Self::Dispatched { .. })
    }

    /// The issued state, by the name its callers write.
    pub const ISSUED: Self = Self::Issued;

    /// Whether the lease still waits for its dispatch.
    pub fn is_issued(self) -> bool {
        matches!(self, Self::Issued)
    }
}

/// What a lease's record keeps of its pick beside the target it books: the pick's other targets
/// and every target's rank, so a `Dispatched` that names a target by its index finds the worker;
/// what the pick stated of its first target, where its issuer hands that (`Self::stating`); and,
/// in a controller, whether the request's part is booked on an admission's load limits, whether
/// a dispatch of the record's own side named no target of the pick (`Self::untaken`), and
/// whether the counts of sends took a single's send at its issue (`Self::issue_counted`).
/// Kept inline: a record is filed inside a decision's clock. The default is a pick of one target
/// at rank 0 that states nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PickRecord {
    /// The pick's targets behind its first, in the pick's order;
    /// `WorkerId(0)` is no target.
    rest: [WorkerId; MAX_TARGETS - 1],
    /// Each target's rank, by its index in the pick.
    ranks: [u16; MAX_TARGETS],
    /// What the pick stated of its first target
    /// ([`Pick::overlap`]), and nothing where its issuer handed none.
    stated: Overlap,
    /// A controller's words of the record, a bit each, in one byte so the record stays 40 bytes:
    /// - `Self::BOOKED`: the pick said its request's part is booked on an admission's load limits,
    ///   and a controller ends that booking behind the events the store reports of the lease;
    /// - `Self::UNTAKEN`: the record's own side was dispatched on no target of the pick, so no
    ///   count took its send, and a controller ends none at its release or completion;
    /// - `Self::ISSUE_COUNTED`: the counts of sends took the record's single where its issue was
    ///   told (`Engine::single_issued`), so its dispatch to the pick's first target tells them
    ///   nothing.
    #[cfg(feature = "controller")]
    marks: u8,
}

impl PickRecord {
    /// The bit of [`Self::booked`].
    #[cfg(feature = "controller")]
    const BOOKED: u8 = 1;
    /// The bit of [`Self::untaken`].
    #[cfg(feature = "controller")]
    const UNTAKEN: u8 = 1 << 1;
    /// The bit of [`Self::issue_counted`].
    #[cfg(feature = "controller")]
    const ISSUE_COUNTED: u8 = 1 << 2;

    /// What a record keeps of the pick `targets`.
    pub fn of(targets: &Targets) -> Self {
        let mut picked = Self::default();
        for (target, rank) in targets.iter().zip(picked.ranks.iter_mut()) {
            *rank = target.dp_rank;
        }
        for (target, id) in targets.iter().skip(1).zip(picked.rest.iter_mut()) {
            *id = target.id;
        }
        #[cfg(feature = "controller")]
        {
            if targets.booked() {
                picked.marks |= Self::BOOKED;
            }
        }
        picked
    }

    /// Whether the record's pick bore the word of a booked part: the
    /// words of its lease end a booking on an admission's load limits.
    #[cfg(feature = "controller")]
    pub(crate) const fn booked(&self) -> bool {
        self.marks & Self::BOOKED != 0
    }

    /// Whether no count took the send of the record's own side: its
    /// dispatch named no target of the pick ([`Self::leave_untaken`]).
    #[cfg(feature = "controller")]
    pub(crate) const fn untaken(&self) -> bool {
        self.marks & Self::UNTAKEN != 0
    }

    /// Says that the dispatch of the record's own side named no target of
    /// the pick ([`LeaseRecord::untaken_at`], [`DecodeSide::untaken_at`]).
    #[cfg(feature = "controller")]
    fn leave_untaken(&mut self) {
        self.marks |= Self::UNTAKEN;
    }

    /// Whether the counts of sends took the record's single where its issue was told
    /// ([`Self::counting_issue`]). A record that says no has its send counted at its dispatch:
    /// one filed by hand, one restored from a gateway's pages, one filed again behind its
    /// deadline ([`Sides::issued_again`]), and every pair's.
    #[cfg(feature = "controller")]
    pub(crate) const fn issue_counted(&self) -> bool {
        self.marks & Self::ISSUE_COUNTED != 0
    }

    /// This record with the word of whether the counts of sends took its single where its issue
    /// was told (`Engine::single_issued`). A controller hands it as it files a single's pick, in
    /// the hold that tells the counts.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) const fn counting_issue(mut self, counted: bool) -> Self {
        if counted {
            self.marks |= Self::ISSUE_COUNTED;
        } else {
            self.marks &= !Self::ISSUE_COUNTED;
        }
        self
    }

    /// What a pair's decode side keeps of the pick `targets`: the decode
    /// of each target behind the first and every target's decode rank. A
    /// target that names no pair keeps none.
    pub fn of_decodes(targets: &Targets) -> Self {
        let mut picked = Self::default();
        let decodes = || targets.iter().map(|target| target.pair.unwrap_or_default());
        for (decode, rank) in decodes().zip(picked.ranks.iter_mut()) {
            *rank = decode.decode_dp_rank;
        }
        for (decode, id) in decodes().skip(1).zip(picked.rest.iter_mut()) {
            *id = decode.decode_id;
        }
        picked
    }

    /// This record with what its pick stated of its first target ([`Pick::overlap`]). A
    /// controller hands it where the spec it decided under has a send count that credits a send's
    /// remainder, which reads it (`Sides::stating`). Under any other spec the record keeps none,
    /// and so does a pair's decode side: a pick states nothing of a decode.
    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn stating(mut self, stated: Overlap) -> Self {
        self.stated = stated;
        self
    }

    /// The worker and the rank at `index` of the pick, for the side that
    /// books `booked` at the index `own`; `None` for an index the pick
    /// holds no target at.
    fn at(&self, booked: WorkerId, own: u8, index: u8) -> Option<(WorkerId, u16)> {
        let place = usize::from(index);
        let rank = *self.ranks.get(place)?;
        if index == own {
            return Some((booked, rank));
        }
        // A side books the pick's first target at its issue: the others
        // stand behind it.
        let id = *self.rest.get(place.checked_sub(1)?)?;
        (id != WorkerId(0)).then_some((id, rank))
    }
}

/// The decode side of a pair's lease, as the store keeps it beside the
/// lease's record ([`Sides`]). The sides share the lease's id and generation.
/// Each has its own target, session verdict, state, and, when live, booking.
///
/// The record is closed: a store's door takes one whole and books by its
/// fields, so a field that joins stops each writer's build until the writer
/// states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a store's door takes one whole, and each writer states every field"
)]
pub struct DecodeSide {
    /// The first decode target of the pick, or the worker the side moved
    /// to at dispatch.
    pub target: WorkerId,
    /// The decodes of the pick's other targets and every target's decode
    /// rank, for that `Dispatched`.
    pub picked: PickRecord,
    /// The request's session under the decode phase.
    pub session: Session,
    /// The verdict on that session's key that the pair of the pick's first target states
    /// ([`Pair::decode_verdict`]). The record's lease keeps the prefill side's.
    pub session_verdict: SessionVerdict,
    /// Where the side stands.
    pub state: LeaseState,
    /// The token-work the side carries when issued.
    pub tokens: u32,
    /// The index of the side's target in the pick.
    pub target_index: u8,
    /// The decode side's own [`LeaseRecord::untold`], under the same rules: each side is placed by
    /// a decision of its own.
    pub untold: bool,
}

impl DecodeSide {
    /// The worker and the rank a `Dispatched` on the side names by its
    /// target `index`: the side's target at its own index,
    /// else the decode of the pick's target at that index
    /// ([`LeaseRecord::target_at`], for this side).
    pub fn target_at(&self, index: u8) -> Option<(WorkerId, u16)> {
        self.picked.at(self.target, self.target_index, index)
    }

    /// [`LeaseRecord::untaken_at`] for the decode side, by its own record. The admissions' own
    /// count takes a side its sessions rule keeps from the profile at that dispatch alone, so it
    /// holds no send of such a side.
    #[cfg(feature = "controller")]
    pub(crate) fn untaken_at(&mut self, index: u8) {
        if self.target_at(index).is_none() {
            self.picked.leave_untaken();
        }
    }

    /// Builds the side's lease from the shared fields on `prefill` and
    /// the decode side's own fields: a dispatch on the side settles its
    /// session's claim by the side's own verdict, never by the prefill
    /// side's. [`Lease::booked`] names the decode target at the read,
    /// including any move at dispatch. A dispatch hook for an issued side
    /// reads the lease as it stood at issue.
    pub fn lease(&self, prefill: &Lease) -> Lease {
        Lease {
            side: Side::Decode,
            target_index: self.target_index,
            booked: self.target,
            session: self.session,
            session_verdict: self.session_verdict,
            tokens: self.tokens,
            ..*prefill
        }
    }
}

/// The mark a pair's record carries: its lease has a decode side, which
/// stands beside the record in the file's list of places. It names no
/// worker: the side's own target is the one place its worker is read
/// ([`Sides`]), and a dispatch that moves the side moves it there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct DecodeMark;

/// One lease as the store holds it: a single's whole, or the prefill part
/// of a pair's.
///
/// The record is closed: a store's door takes one whole and books by its
/// fields, so a field that joins stops each writer's build until the writer
/// states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a store's door takes one whole, and each writer states every field"
)]
pub struct LeaseRecord {
    pub lease: Lease,
    /// The gateway the lease was issued to; the pair (gateway, lease id) is
    /// the key.
    pub gateway: GatewayId,
    /// The request id's fingerprint, for `Explain`.
    pub request: u64,
    /// The worker the lease books: the pick's first target, until a
    /// `Dispatched` names another one ([`LeaseRecord::target_at`]).
    pub target: WorkerId,
    /// The pick's other targets and the ranks, for that `Dispatched`.
    pub picked: PickRecord,
    /// `Some` on a pair's lease, whose decode side is filed beside the record and keeps its own
    /// worker, state and booking ([`Sides`]); `None` on a single's.
    pub decode: Option<DecodeMark>,
    /// Kept from its profile ([`RulePlaced::Untold`](crate::document::spec::RulePlaced::Untold)).
    ///
    /// # Invariants
    /// - It belongs to the record's own side, a single or a pair's prefill; the decode side keeps
    ///   its own ([`DecodeSide::untold`]).
    /// - Its decider writes it from the decision (`lease_events::stages_hear`) and tells no stage
    ///   of the issue.
    /// - At its dispatch the session table hears, and no stage and no send count does; an end and
    ///   a release are reported as any lease's.
    /// - No replication entry of a record exists yet, and no wire carries it: a lease a controller
    ///   restores from a gateway's `Hello` pages reads as one its profile was told of.
    pub untold: bool,
    /// The term of the leader that issued the lease.
    pub term: u64,
    pub issued_at: Instant,
    /// Past it, an issued side is released as abandoned. A decode side issued with its prefill has
    /// it written anew at each deadline while that prefill is dispatched, and once after its end.
    pub dispatch_deadline: Instant,
    /// The state of a single's lease or a pair's prefill side.
    pub state: LeaseState,
}

impl LeaseRecord {
    /// The worker and the rank a `Dispatched` names by its target `index`:
    /// the target the lease books at the lease's own index, else the
    /// pick's target at that index. `None` for an index the pick holds no
    /// target at, and for the pick's first target once a dispatch moved
    /// the lease: the record keeps the target it books in that one's
    /// place. No caller asks then, since a lease moves once.
    pub fn target_at(&self, index: u8) -> Option<(WorkerId, u16)> {
        self.picked.at(self.target, self.lease.target_index, index)
    }

    /// The record's own lease, a single's or a pair's prefill side, as the
    /// store tells of it at a dispatch and at an end: it names the worker
    /// the record books ([`Lease::booked`]), whatever the lease on file
    /// names. The record's target is the one place the store reads it
    /// from, and a dispatch that moves the lease moves it there.
    fn own(&self) -> Lease {
        Lease {
            booked: self.target,
            ..self.lease
        }
    }

    /// Says, at a dispatch of the record's own side under `index`, that
    /// no count takes its send where the index names no target of the
    /// pick ([`PickRecord::untaken`]). The file's door says it where it
    /// marks such a side dispatched: its teller is lent that dispatch only
    /// where the index names a target ([`Sides::with_held_single`],
    /// [`Sides::with_held_pair`]).
    #[cfg(feature = "controller")]
    pub(crate) fn untaken_at(&mut self, index: u8) {
        if self.target_at(index).is_none() {
            self.picked.leave_untaken();
        }
    }
}

/// A lease on file, both its parts as one hold of the file reads them:
/// the record and, where the record carries the mark of a pair's lease,
/// its decode side. The prefill side of a pair is the record's own lease,
/// target and state. What a frame on a side names is read here.
///
/// The record is closed: a store builds it as its answer, so a part that
/// joins stops each store's build until the store states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a store builds it as its answer and states every part"
)]
pub struct Sides {
    pub record: LeaseRecord,
    /// The decode side of a pair's lease; `None` for a single's.
    pub decode: Option<DecodeSide>,
}

impl Sides {
    /// The worker and the rank a `Dispatched` on `side` names by its
    /// target `index`: on a pair's decode side the decode of that target,
    /// else [`LeaseRecord::target_at`].
    pub fn target_of(&self, side: Side, index: u8) -> Option<(WorkerId, u16)> {
        match self.decode {
            Some(decode) if side == Side::Decode => decode.target_at(index),
            _ => self.record.target_at(index),
        }
    }

    /// The index at which this lease's pick holds the target `page` books
    /// on `side`, as a `Dispatched` on that side names it
    /// ([`Self::target_of`]): `page` is what a gateway's pages state of the
    /// lease. `None` where the pick holds no such target on that side.
    #[cfg(feature = "controller")]
    pub(crate) fn place_of(&self, page: &Self, side: Side) -> Option<u8> {
        let own = match page.decode {
            Some(decode) if side == Side::Decode => decode.target_index,
            _ => page.record.lease.target_index,
        };
        let named = page.target_of(side, own)?;
        let mut places = (0..).map_while(|at| Some((at, self.target_of(side, at)?)));
        places.find_map(|(at, held)| (held == named).then_some(at))
    }

    /// The lease `side` names and where that side stands. A pair holds a
    /// prefill side, the record's own lease and state, and a decode side;
    /// `None` for another side. A single's lease reads no side: it is its
    /// one lease under any. Each side's lease names its own target. The
    /// state says whether the side is live.
    pub fn side(&self, side: Side) -> Option<(Lease, LeaseState)> {
        let record = &self.record;
        let Some(decode) = self.decode else {
            return Some((record.own(), record.state));
        };
        match side {
            Side::Prefill => Some((record.own(), record.state)),
            Side::Decode => Some((decode.lease(&record.lease), decode.state)),
            Side::Single | Side::Encode => None,
        }
    }

    /// The instant of the dispatch `said` where that dispatch filed the lease again, read off the
    /// lease as the end of its dispatch deadline left it: the side the dispatch names (the
    /// record's own, or a pair's decode) stands released as abandoned, and the dispatch took it up
    /// again after the lease left its file or while its other side was in flight. A store hands a
    /// lease so with that one dispatch alone; any other dispatch it reports of a lease on file
    /// found the side it names waiting, or a decode side chosen. `None` for any other event.
    ///
    /// The event is matched first: only a dispatch reads a state, of the one side it names.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn filed_again_by(&self, said: Said) -> Option<Instant> {
        let Said::Dispatched(dispatch, at) = said else {
            return None;
        };
        let abandoned = |state| state == LeaseState::Released(ReleaseReason::Abandoned);
        let named = match (dispatch.side, self.decode) {
            (Side::Decode, Some(decode)) => abandoned(decode.state),
            (Side::Prefill, _) | (_, None) => abandoned(self.record.state),
            _ => false,
        };
        named.then_some(at)
    }

    /// The lease as its store filed it again ahead of the dispatch that
    /// names it ([`Self::filed_again_by`]): each side the deadline's end
    /// released stands issued. A decode side that stood chosen stands
    /// chosen, a side in flight stays in flight, and a side that had ended
    /// stands as it ended. The store remembers no pair a side of which
    /// another word released as abandoned, and takes up no such side on
    /// file, so each side that reads so here is one that end took.
    /// The dispatch is told over this lease, by the rule of a lease on
    /// file. A single taken up so is counted at that dispatch: the count of
    /// its first issue may have ended, so the lease says no such issue
    /// ([`PickRecord::issue_counted`]).
    #[cfg(feature = "controller")]
    pub(crate) fn issued_again(&self) -> Self {
        let again = |state| match state {
            LeaseState::Released(ReleaseReason::Abandoned) => LeaseState::Issued,
            state => state,
        };
        Self {
            record: LeaseRecord {
                state: again(self.record.state),
                picked: self.record.picked.counting_issue(false),
                ..self.record
            },
            decode: self.decode.map(|decode| DecodeSide {
                state: again(decode.state),
                ..decode
            }),
        }
    }

    /// For a lease its store filed again ([`Self::issued_again`]), whose stages heard each side
    /// released at its deadline: calls `told` with the issue of each side that stands issued, the
    /// record's own first, under the lease its first issue was told under and the pick on file.
    /// A decode side that stands chosen has no issue and is not told.
    ///
    /// A single's pick is the record's targets by worker and rank ([`Self::single_on_file`]). Both
    /// sides of a pair go under the pick a chosen decode's dispatch lends ([`Self::pick_on_file`]),
    /// so a prefill told again reads its own target whatever target its decode side went to. Each
    /// pick states its sides' `untold` as filed, which the caller asks as at a first issue; its
    /// targets bear the default position, and it bears no trace beside its generation.
    #[cfg(feature = "controller")]
    pub(crate) fn with_issues(&self, mut told: impl FnMut(&Lease, &Decision)) {
        let record = &self.record;
        let own = record.own();
        let targets = match &self.decode {
            Some(decode) => self.pick_on_file(decode),
            None => self.single_on_file(),
        };
        let pick = lent_pick(targets, own.generation);
        if record.state.is_issued() {
            told(&own, &pick);
        }
        if let Some(decode) = self.decode.filter(|decode| decode.state.is_issued()) {
            told(&decode.lease(&record.lease), &pick);
        }
    }

    /// The targets of a single's pick as its record keeps them, lent with
    /// the issue of a lease its store filed again ([`Self::with_issues`]):
    /// each target's worker and rank, in the pick's order, under the
    /// record's word of who hears ([`LeaseRecord::untold`]).
    #[cfg(feature = "controller")]
    fn single_on_file(&self) -> Targets {
        let record = &self.record;
        let mut targets = targets_under(record.untold);
        for (id, dp_rank) in (0..=u8::MAX).map_while(|index| record.target_at(index)) {
            targets.push(Target {
                id,
                dp_rank,
                ..Target::default()
            });
        }
        targets
    }

    /// Calls `told` with a single's lease as a host that held its decision would lend it with
    /// `said` ([`HeldDecision`]), built from the record in this call's frame; a controller reports
    /// a single's events through it, by the rule of a guard's lease. `None`, and no call, for a
    /// pair's lease and for a dispatch that names no target of the pick. The parts, as they stood
    /// before the event:
    /// - the lease: the record's own, as issued, or after a dispatch on its index and worker;
    /// - the target: a dispatch's by its index; an end's or a release's is the one the lease books;
    /// - the pick: no target, with the record's statement where `Sides::stating` lends it, else
    ///   with its [`LeaseRecord::untold`];
    /// - the decode side: a single's, as a guard lends it: no session, the lease's own three
    ///   sizes, never chosen.
    #[inline]
    pub fn with_held_single<R>(
        &self,
        said: Said,
        told: impl FnOnce(&HeldDecision<'_>) -> R,
    ) -> Option<R> {
        if self.decode.is_some() {
            return None;
        }
        let record = &self.record;
        let own = record.lease.target_index;
        let (index, (id, dp_rank)) = match said {
            Said::Dispatched(dispatch, _) => {
                let index = dispatch.target_index;
                (index, record.target_at(index)?)
            }
            // An end is of the worker the lease books, whatever its index.
            Said::Completed(_) | Said::Released(..) => {
                let booked = record.target_at(own);
                (own, booked.unwrap_or((record.target, 0)))
            }
        };
        let lease = record.own();
        let target = Target {
            id,
            dp_rank,
            ..Target::default()
        };
        let stating = self.stating(said);
        let decision = match &stating {
            Some(stating) => stating,
            None if record.untold => &UNTOLD_PICK,
            None => &EMPTY_PICK,
        };
        Some(told(&HeldDecision {
            decision,
            lease: &lease,
            index,
            target: &target,
            decode: HeldDecode {
                session: Session::NONE,
                tokens: lease.tokens,
                chars: lease.chars,
                bytes: lease.bytes,
                chosen: false,
            },
        }))
    }

    /// Calls `told` with a pair's lease as a host that held its decision would lend it
    /// ([`HeldDecision`]), built from the file with the parts as they stood before `said`; a
    /// controller reports a pair's events through it, by the rule of a guard's lease. No call for a
    /// single's lease, nor for an event on a side a pair does not hold. The lease is the record's
    /// own (no dispatch moves a pair's prefill); the decode side is the file's session, tokens and
    /// chosen state, with the record lease's text sizes (a frame states none). Unlike a guard's, a
    /// release behind a dispatch that moved the decode side names the worker it went to (first
    /// target, index 0), so states no claim of the side's verdict. It calls:
    /// - for a dispatch, once, where its index names a target of the named side's pick;
    /// - for an end, once per side it names that is issued or dispatched (or is a decode side still
    ///   chosen that a release names alone), with the event as said of that side; a release that
    ///   names no side and ends both live sides calls once, as said, at the prefill's index.
    pub fn with_held_pair(&self, said: Said, mut told: impl FnMut(&HeldDecision<'_>, Said)) {
        let Some(decode) = &self.decode else {
            return;
        };
        let record = &self.record;
        let lease = record.own();
        let side = HeldDecode {
            session: decode.session,
            tokens: decode.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: decode.state.is_chosen(),
        };
        let mut lend = |decision: &Decision, index: u8, target: Target, said: Said| {
            let held = HeldDecision {
                decision,
                lease: &lease,
                index,
                target: &target,
                decode: side,
            };
            told(&held, said);
        };
        // The worker and the rank each side stands on.
        let prefill = record
            .target_at(lease.target_index)
            .unwrap_or((record.target, 0));
        let stands = decode
            .target_at(decode.target_index)
            .unwrap_or((decode.target, 0));
        // The decode the side was issued on: a claim names it, also behind
        // a dispatch that moved the side.
        let issued_on = match decode.session_verdict {
            SessionVerdict::Claimed(first) => first,
            _ => decode.target,
        };
        // Each side's own word, as its issue filed it: a pick states the
        // prefill side's, and its pairs the decode side's.
        let (untold, empty, placing) = self.words(decode);
        // The pick of a decode side's event: its first target alone, naming the decode `first`.
        // It states the side's verdict where `first` is the decode the side was issued on, and
        // none on another: a pair states a claim on its own decode alone.
        let verdict = DecodeVerdict::of(decode.session_verdict);
        let first_alone = |first: WorkerId| {
            let verdict = if first == issued_on {
                verdict
            } else {
                DecodeVerdict::NONE
            };
            let mut targets = targets_under(untold);
            targets.push(pair_target(prefill, Some((first, 0)), verdict, placing));
            lent_pick(targets, lease.generation)
        };
        let named = match said {
            Said::Dispatched(dispatch, _) => {
                let index = dispatch.target_index;
                let (to, paired) = (record.target_at(index), decode.target_at(index));
                let none = DecodeVerdict::NONE;
                let target = pair_target(to.unwrap_or(prefill), paired, none, placing);
                match dispatch.side {
                    Side::Prefill if to.is_some() => {
                        let stating = self.stating(said);
                        lend(stating.as_ref().unwrap_or(empty), index, target, said);
                    }
                    // The side's issue too: its pick goes to the stages.
                    Side::Decode if paired.is_some() && side.chosen => {
                        let pick = lent_pick(self.pick_on_file(decode), lease.generation);
                        lend(&pick, index, target, said);
                    }
                    Side::Decode if paired.is_some() => {
                        lend(&first_alone(issued_on), index, target, said);
                    }
                    _ => {}
                }
                return;
            }
            Said::Completed(outcome) => Some(outcome.side),
            Said::Released(named, _) => named,
        };
        // A release that names no side and ends two live sides is lent once, as it is said: the
        // rule then tells the session table of both ahead of any stage. Any other end is lent per
        // side, and a release names its side.
        let ends = |side| named.is_none_or(|named| named == side);
        let of = |side| match said {
            Said::Released(_, reason) => Said::Released(Some(side), reason),
            said => said,
        };
        let target = pair_target(prefill, Some(stands), DecodeVerdict::NONE, placing);
        let ends_prefill = ends(Side::Prefill) && record.state.is_live();
        // A release that names a decode still chosen ends that side too.
        let named_chosen = side.chosen && matches!(said, Said::Released(Some(Side::Decode), _));
        let ends_decode = ends(Side::Decode) && (decode.state.is_live() || named_chosen);
        if ends_prefill && ends_decode {
            // One word ends both live sides: its pick names the worker
            // the decode side stands on, and it bears the prefill's index.
            let pick = first_alone(decode.target);
            lend(&pick, lease.target_index, target, said);
            return;
        }
        if ends_prefill {
            // A decode that stands chosen leaves with its prefill's release, which names the
            // decode the side is filed on, as a release of that decode alone does: no stage heard
            // of the side, and neither event reaches one for it.
            let leaves = side.chosen && matches!(said, Said::Released(..));
            let pick = leaves.then(|| first_alone(decode.target));
            let pick = pick.as_ref().unwrap_or(empty);
            lend(pick, lease.target_index, target, of(Side::Prefill));
        }
        if ends_decode {
            // A release names the worker the side stands on, so behind a move it states no claim
            // and a failed commit's or late decision's release takes none back. A completion names
            // the decode the side was issued on and states the claim as the side keeps it.
            let first = match said {
                Said::Released(..) => decode.target,
                _ => issued_on,
            };
            let pick = first_alone(first);
            lend(&pick, decode.target_index, target, of(Side::Decode));
        }
    }

    /// The pick of no target and no trace carrying the record's statement (`PickRecord::stating`)
    /// to a send count that credits a send's remainder: at a single's or a prefill's dispatch,
    /// which counts the send less what its worker holds (`lease_events::holding`), and at a
    /// single's end after that dispatch, which gives it back. `None`, and the usual pick is lent,
    /// for an end with no dispatch ahead, no statement or a miss, or an `untold` side.
    #[inline]
    fn stating(&self, said: Said) -> Option<Decision> {
        let stated = self.record.picked.stated;
        let holds = stated.blocks != 0 && !self.record.untold;
        // A record that keeps no statement tests no more than it did.
        let reads = holds
            && (matches!(said, Said::Dispatched(..))
                || matches!(self.record.state, LeaseState::Dispatched { .. }));
        reads.then(|| {
            let mut targets = Targets::new();
            targets.state(stated);
            lent_pick(targets, 0)
        })
    }

    /// A pair's pick as its record keeps it, for a chosen decode's dispatch (its issue) and an
    /// issue told again: each target's two workers and ranks, the first pair alone stating the
    /// side's verdict, up to the first target either side keeps none at. A decode side that went
    /// to another target keeps its worker in the first one's place, so that target bears no pair
    /// and no pair states the verdict; no decode event goes under it, as that side is not issued.
    fn pick_on_file(&self, decode: &DecodeSide) -> Targets {
        let named = |index: u8| {
            let paired = decode.target_at(index);
            let prefill = self.record.target_at(index)?;
            (index == 0 || paired.is_some()).then_some((prefill, paired))
        };
        let mut verdict = DecodeVerdict::of(decode.session_verdict);
        let (untold, _, placing) = self.words(decode);
        let mut targets = targets_under(untold);
        for (prefill, paired) in (0..=u8::MAX).map_while(named) {
            let verdict = mem::take(&mut verdict);
            targets.push(pair_target(prefill, paired, verdict, placing));
        }
        targets
    }

    /// Each side's `untold` as a pick lent of a pair's lease states it: the prefill side's (for
    /// [`targets_under`]), the pick of no target under it, and the decode side's placing per pair.
    /// No pair says the canary's bit ([`DecodePlacing::under_canary`]): the memory store keeps a
    /// pair's canary for its decode call alone, and no record here holds it.
    fn words(&self, decode: &DecodeSide) -> (bool, &'static Decision, DecodePlacing) {
        let placing = if decode.untold {
            DecodePlacing::RULE_UNTOLD
        } else {
            DecodePlacing::STAGES
        };
        let empty = if self.record.untold {
            &UNTOLD_PICK
        } else {
            &EMPTY_PICK
        };
        (self.record.untold, empty, placing)
    }
}

/// The targets a pick lent of a pair's lease starts from, under its
/// prefill side's word: made where a pick is built, as a pick of a told
/// side always was.
const fn targets_under(untold: bool) -> Targets {
    if untold {
        Targets::untold()
    } else {
        Targets::new()
    }
}

/// A pair's target as a file of leases names it: the prefill's worker and
/// rank, with the decode's in its pair, which states `decode_verdict` and
/// the decode side's own word, `decode_placing`. A file keeps no position,
/// and each bears the default one, 0.
fn pair_target(
    (id, dp_rank): (WorkerId, u16),
    decode: Option<(WorkerId, u16)>,
    decode_verdict: DecodeVerdict,
    decode_placing: DecodePlacing,
) -> Target {
    let pair = decode.map(|(decode_id, decode_dp_rank)| Pair {
        decode_id,
        decode_dp_rank,
        decode_verdict,
        decode_placing,
        ..Pair::default()
    });
    Target {
        id,
        dp_rank,
        pair,
        ..Target::default()
    }
}

/// The pick of no target and no trace lent with a single's events (none carries its pick to a
/// stage) and a pair's prefill events, but for a release that also ends the decode side.
static EMPTY_PICK: Decision = lent_pick(Targets::new(), 0);

/// [`EMPTY_PICK`] for a lease kept from its profile ([`LeaseRecord::untold`]), which says so as
/// the pick of a host that held the decision does.
static UNTOLD_PICK: Decision = lent_pick(Targets::untold(), 0);

/// A pick of `targets` under no trace beside `generation`, with no verdict
/// on a session key.
const fn lent_pick(targets: Targets, generation: u64) -> Decision {
    Decision::Pick(Pick {
        targets,
        trace: Trace {
            profile: Trace::NO_PROFILE,
            survivors: Survivors::counted(0),
            top: [(WorkerId(0), 0.0); TRACE_TOP],
            top_len: 0,
            seed: 0,
            generation,
            lifted: LiftedVeto::None,
        },
        session_verdict: SessionVerdict::None,
    })
}

/// Why a lease was not recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LeaseRefused {
    /// The record's term is above the store's: the issuer has not noticed it
    /// lost, or this replica has not noticed it won.
    TermAhead { lease: u64, store: u64 },
    /// The (gateway, lease id) pair is on file already.
    Duplicate,
    /// No id is minted under the record's term: it is the store's own no more, is 2^31 or above,
    /// or its counter (1 to 2^32 - 1) is spent. Equal terms say the term itself mints no more.
    Unminted { lease: u64, store: u64 },
    /// The id's file is not settled: an unclaimed counter block of the store's term, or a term the
    /// store can still take. Taken once a claim settles it; a store of one file never refuses so.
    Unclaimed,
    /// Controller only: neither the decision's world nor the store lists a side's worker, the store
    /// at the decision's term or a decode call's lease still taking a decode. No id minted.
    NoMember,
}
