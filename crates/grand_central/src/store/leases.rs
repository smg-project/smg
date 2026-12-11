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

/// What a lease's record keeps of its pick beside the target it books: the
/// pick's other targets and every target's rank, so a `Dispatched` that
/// names a target by its index finds the worker. It keeps too what the
/// pick stated of its first target, where its issuer hands that
/// (`Self::stating`): the dispatch a file tells later is lent it, and a
/// single's end behind that dispatch. A controller's record keeps the
/// pick's word that its request's part stands booked on an admission's
/// load limits. It keeps too the word that a dispatch of its own side
/// named no target of the pick
/// (`Self::untaken`). Kept inline: a record is filed inside a decision's
/// clock. The default is a pick of one target at rank 0 that states
/// nothing.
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
    /// Whether the pick bore the word that its request's part stands
    /// booked on an admission's load limits. A controller ends that booking
    /// behind the words its file tells of the lease.
    #[cfg(feature = "controller")]
    booked: bool,
    /// Whether a dispatch of the record's own side named no target of
    /// the pick. The file marks that side dispatched all the same and
    /// tells nothing of the dispatch, so no count took the side's send. A
    /// controller's teller ends no send at a release or a completion that
    /// finds the side so. A pair's decode side keeps the word in its own
    /// record.
    #[cfg(feature = "controller")]
    untaken: bool,
}

impl PickRecord {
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
            picked.booked = targets.booked();
        }
        picked
    }

    /// Whether the record's pick bore the word of a booked part: the
    /// words of its lease end a booking on an admission's load limits.
    #[cfg(feature = "controller")]
    pub(crate) const fn booked(&self) -> bool {
        self.booked
    }

    /// Whether no count took the send of the record's own side: its
    /// dispatch named no target of the pick ([`Self::leave_untaken`]).
    #[cfg(feature = "controller")]
    pub(crate) const fn untaken(&self) -> bool {
        self.untaken
    }

    /// Says that the dispatch of the record's own side named no target of
    /// the pick ([`LeaseRecord::untaken_at`], [`DecodeSide::untaken_at`]).
    #[cfg(feature = "controller")]
    fn leave_untaken(&mut self) {
        self.untaken = true;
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

    /// This record with what its pick stated of its first target
    /// ([`Pick::overlap`]). A controller hands it where a count of sends
    /// of the document it decided under credits a send's remainder: the
    /// count reads how much of the prompt the worker holds from it, at the
    /// dispatch the file tells and at a single's end behind that dispatch
    /// (`Sides::stating`). Under any other document the record keeps
    /// none, and so does a pair's decode side: a pick states nothing of a
    /// decode.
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
    /// What the side's decision did with that session's key: the verdict
    /// the pair of its pick's first target states
    /// ([`Pair::decode_verdict`](crate::engine::decision::Pair::decode_verdict)),
    /// by that pair's decode. The record's lease keeps the prefill side's.
    pub session_verdict: SessionVerdict,
    /// Where the side stands.
    pub state: LeaseState,
    /// The token-work the side carries when issued.
    pub tokens: u32,
    /// The index of the side's target in the pick.
    pub target_index: u8,
    /// The side is kept from its profile: the binding's sessions rule
    /// placed it alone, and the rule says such a request is none of the
    /// profile's own ([`RulePlaced::Untold`]). The decider that files the
    /// side writes the word from the decision in hand
    /// (`lease_events::stages_hear`), as it writes the record's own for
    /// the prefill side ([`LeaseRecord::untold`]), and tells no stage the
    /// side's issue. The store's teller reads it at the side's dispatch.
    ///
    /// [`RulePlaced::Untold`]: crate::document::spec::RulePlaced::Untold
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

    /// Says, at a dispatch of the side under `index`, that no count takes
    /// its send where the index names no target of the side's pick
    /// ([`PickRecord::untaken`], of the side's own record). The file's
    /// door says it where it marks such a side dispatched: its teller is
    /// lent that dispatch only where the index names a target
    /// ([`Sides::with_held_pair`]). The admissions' own count takes a
    /// side its sessions rule keeps from the profile at that dispatch
    /// alone, so it holds no send of such a side.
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
    /// The mark of a pair's lease. `None` marks a single's lease and no
    /// pair's: a pair is filed with its decode side
    /// ([`MemoryStore::issue_pair`](crate::store::MemoryStore::issue_pair)),
    /// and the door that files it sets the
    /// mark, as a door that files a record alone clears it. The mark says
    /// that a decode side stands beside the record and nothing of that
    /// side: its worker, its state and its booking are the side's own
    /// word ([`Sides`]).
    pub decode: Option<DecodeMark>,
    /// The lease's request is kept from its profile: the binding's sessions
    /// rule placed it alone, and the rule says such a request is none of
    /// the profile's own ([`RulePlaced::Untold`]). The decider that files
    /// the lease writes the word from the decision in hand
    /// (`lease_events::stages_hear`), and tells no stage the issue. The
    /// store's teller reads it at the dispatch: the session table hears,
    /// and no stage and no count of sends does. An end and a release are
    /// told as any lease's.
    ///
    /// The word is the record's own lease's: a single's, or the prefill
    /// side's of a pair. A pair's decode side keeps its own beside its
    /// verdict ([`DecodeSide::untold`]), since each side is placed by a
    /// decision of its own. The door that files a pair keeps both as its
    /// caller wrote them.
    ///
    /// No replication entry of a lease's record exists yet, so none is
    /// written for the word: the entry that carries a record will carry
    /// it. No wire carries the word either: a lease a stock controller
    /// restores from a gateway's `Hello` pages reads as one its profile
    /// was told of. The store's restore door
    /// ([`MemoryStore::restore`](crate::store::MemoryStore::restore))
    /// files a record as its caller wrote it, with no decode side.
    ///
    /// [`RulePlaced::Untold`]: crate::document::spec::RulePlaced::Untold
    pub untold: bool,
    /// The term of the leader that issued the lease.
    pub term: u64,
    pub issued_at: Instant,
    /// Past it, an issued side is released as abandoned. A file writes it
    /// anew for a pair's decode side that was issued with its prefill:
    /// at each deadline while that prefill is dispatched, and once behind
    /// the prefill's end.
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

    /// The read of the dispatch `said`, where that dispatch filed the lease
    /// again: the store hands the lease as the end of its dispatch deadline
    /// left it. The side the dispatch names stands released as abandoned:
    /// the record's own side, a single's lease or a pair's prefill, or a
    /// pair's decode. The lease had left its file, or it stood on file by
    /// its other side, in flight, and the dispatch took the named side up
    /// again there. A store hands a lease so with the one dispatch that
    /// filed it again, and with no other: any other dispatch it tells of a
    /// lease on file found the side it names waiting, or a decode side
    /// chosen. `None` for any other word.
    ///
    /// The word is read first, and a dispatch reads the state of the one
    /// side it names: no other word is asked a state.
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
    /// file.
    #[cfg(feature = "controller")]
    pub(crate) fn issued_again(&self) -> Self {
        let again = |state| match state {
            LeaseState::Released(ReleaseReason::Abandoned) => LeaseState::Issued,
            state => state,
        };
        Self {
            record: LeaseRecord {
                state: again(self.record.state),
                ..self.record
            },
            decode: self.decode.map(|decode| DecodeSide {
                state: again(decode.state),
                ..decode
            }),
        }
    }

    /// Calls `told` with the issue of each side that stands issued, the
    /// record's own first: for a lease its store filed again
    /// ([`Self::issued_again`]), whose stages heard each of those sides
    /// released at its deadline. Each call lends the side's lease as its
    /// first issue was told under, and the pick as the file keeps it.
    ///
    /// - **A single's lease** is the record's own, under a pick of the
    ///   targets the record keeps, each by its worker and its rank
    ///   ([`Self::single_on_file`]).
    /// - **A pair's prefill** is the record's own too. **Its decode side**
    ///   is told under the lease the side lends ([`DecodeSide::lease`]),
    ///   the one its first issue was told under: a side that stands chosen
    ///   has no issue, and none is told. Both go under the pick a chosen
    ///   decode's dispatch lends ([`Self::pick_on_file`]). That pick names
    ///   its first target whatever the decode side keeps there, so a
    ///   prefill told again reads its own target whatever target its decode
    ///   side went to: a stage that books at its issue books the prefill's
    ///   worker.
    ///
    /// Each pick states its sides' words of who hears, as the file keeps
    /// them ([`LeaseRecord::untold`], [`DecodeSide::untold`]): the caller
    /// asks the pick, as the teller of a first issue does. A file keeps no
    /// position and no trace, so each target bears the default position
    /// and the pick no trace beside its generation.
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

    /// Calls `told` with a single's lease as a host that held its decision
    /// would lend it with `said` ([`HeldDecision`]): the view a request's
    /// guard lends its engine, made from the record on file. `None`, and
    /// no call, for a pair's lease, which is no single's, and for a
    /// dispatch that names no target of the pick: it tells nothing of the
    /// lease. A served controller tells a single's words through this
    /// view, by the rule a guard's lease is told by.
    ///
    /// The parts are read as they stood before the word:
    ///
    /// - **The lease** is the record's own as it stands: the lease as
    ///   issued until a dispatch, and behind one the lease on the index and
    ///   the worker the dispatch took, which every word behind a dispatch
    ///   is told under.
    /// - **The target** is the one the word is about. A dispatch names it
    ///   by its frame's index. An end and a release name the one the lease
    ///   books.
    /// - **The pick** is one of no target: no word of a single carries its
    ///   pick to a stage. It says what the record says of who is told
    ///   ([`LeaseRecord::untold`]), and what the record keeps of the pick's
    ///   statement (`Sides::stating`): the two words of a pick a single's
    ///   telling reads. The statement is lent with a dispatch and with an
    ///   end behind one, so that end gives back what the dispatch counted.
    /// - **The decode side** is a single's, as a guard lends it: no
    ///   session, the lease's own three sizes, never chosen.
    ///
    /// The view is made in this call's frame and lent there: no part of it
    /// is moved. One pick is built, for such a word of a record that keeps
    /// a statement of blocks held.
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

    /// Calls `told` with a pair's lease as a host that held its decision
    /// would lend it ([`HeldDecision`]): once for each side `said` is of,
    /// with the word as it is said of that side, and once in all for a
    /// release that names no side where both sides are issued or
    /// dispatched, with the word as it is said. A served controller tells
    /// a pair's words through this view, by the rule a guard's lease is
    /// told by. No call for a single's lease, which is no pair's.
    ///
    /// A file meets words no guard says, and the calls turn them into
    /// words the rule knows:
    ///
    /// - **An end** is lent for a side that is issued or dispatched, and a
    ///   release for a decode side still chosen that it names alone: a
    ///   second end of a side, and a completion of a decode side still
    ///   chosen, call nothing. A release that names no side is lent once
    ///   where both sides are issued or dispatched, under the word that
    ///   names none, with the decode side's first target: the rule a
    ///   guard's lease is told by then tells the session table both of
    ///   them ahead of any stage. Where one such side stands, it is lent
    ///   as that side's word.
    /// - **A dispatch** is lent for the side it names, where its index
    ///   names a target of the pick on that side. A word on a side a pair
    ///   does not hold calls nothing.
    ///
    /// The parts are read as they stood before the word:
    ///
    /// - **The lease** is the record's own, the prefill side's as issued:
    ///   no dispatch moves a pair's prefill.
    /// - **The target** is the one the word is about, in a pair's form: the
    ///   prefill's worker and rank, with the decode's in its pair. A
    ///   dispatch names both by its frame's index. An end names the worker
    ///   each side books. The index is the dispatch's, and at an end the
    ///   side's own: the prefill's where one release ends both sides.
    /// - **The decode side** is the file's: its session, its token count,
    ///   and whether it stands chosen. Its two text sizes are the record's
    ///   lease's. A frame states a count and no text's length, so a
    ///   controller files every lease with neither, and the file keeps no
    ///   second pair of them for the side.
    /// - **Each side's word** stands in every pick lent, as a decision's
    ///   pick states it: the record's own for the prefill side
    ///   ([`LeaseRecord::untold`]), and the decode side's on each pair
    ///   ([`DecodeSide::untold`]). The rule reads the word of the side a
    ///   call is of (`lease_events::stages_hear`), as off a guard's pick.
    /// - **The pick** is one of no target with a word of the prefill side,
    ///   which reads none. With the prefill's dispatch it states what the
    ///   record keeps of the pick's statement (`Sides::stating`), which
    ///   is of the prefill. With a word of the decode side it is the pick's
    ///   first target as the rule reads it: the decode the side's lease
    ///   books, by its id, with the side's own session verdict, but for a
    ///   release behind a dispatch on another worker (below). A release
    ///   that names no side and ends two live sides is lent that first
    ///   target, as the decode side's own release is. The release
    ///   of a prefill whose decode stands chosen ends that side with it and
    ///   is lent that first target too, as a release that names such a
    ///   decode alone is: no stage heard of the side, and neither word
    ///   reaches one for it. The
    ///   dispatch of a side that stood chosen is the side's issue too, and
    ///   carries its pick to the stages. There the pick is every target
    ///   the record keeps, each side's worker and rank, under no trace
    ///   beside the generation. The first target's pair states the side's
    ///   verdict and no pair behind it states one, as in the pick the
    ///   side's decision made. The record keeps no position, and each
    ///   target bears the default one, 0: a stage reads a worker by its
    ///   id.
    ///
    /// The first target's decode is the one the side was issued on. A
    /// dispatch on another target moves the side, and the file keeps the
    /// worker it went to in the first one's place. Where the side's verdict
    /// is a claim, the claim still names the first: a completion is lent
    /// that worker as the first, and states the claim as the side keeps
    /// it, on the worker the side went to. A release behind a dispatch is
    /// a word no guard says, since a guard ends a side it sent by a
    /// completion. It is lent the worker the side went to as the first: the
    /// release names that worker under index 0. The rule states a guard's
    /// release on the first target's decode, so behind a dispatch that
    /// moved the side the two hosts would name two workers: the file keeps
    /// the side's target and not the first.
    ///
    /// A pick's first pair states a claim on its own decode and on no
    /// other. So a release states the side's claim where the side stands
    /// on the worker it claimed, and no claim behind a dispatch on another
    /// worker. Behind that dispatch the side's claim stands no more, and a
    /// claim that stands on the key is another decision's. A release for a
    /// commit that failed, or one that says a late decision, takes back
    /// the claim it states: there it takes back none.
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
        // The pick of a decode side's word: its first target alone, which
        // names the decode `first`. It states the side's verdict where
        // `first` is the decode the side was issued on, and none on
        // another: a pair states a claim on its own decode alone.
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
        // An end is of each side the word names that is issued or
        // dispatched. A release that names no side and ends two live sides
        // is lent once, as it is said: the rule then tells the session
        // table both of them ahead of any stage. Any other end is lent a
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
            // A decode that stands chosen leaves with its prefill's
            // release: the word names the decode the side is filed on.
            let leaves = side.chosen && matches!(said, Said::Released(..));
            let pick = leaves.then(|| first_alone(decode.target));
            let pick = pick.as_ref().unwrap_or(empty);
            lend(pick, lease.target_index, target, of(Side::Prefill));
        }
        if ends_decode {
            // A release names the worker the side stands on.
            let first = match said {
                Said::Released(..) => decode.target,
                _ => issued_on,
            };
            let pick = first_alone(first);
            lend(&pick, decode.target_index, target, of(Side::Decode));
        }
    }

    /// The pick lent with `said` where the word reads what the record
    /// keeps of its decision's pick (`PickRecord::stating`): no target,
    /// under no trace, and that statement, which is of the pick's first
    /// target. A count of sends that credits a send's remainder reads it
    /// at two words. The dispatch of a single, or of a pair's prefill,
    /// counts the send less what its worker holds
    /// (`lease_events::holding`), on the pick's first target alone. The
    /// end of a single's send gives back what that dispatch put in: its
    /// completion, and a release that finds the lease dispatched, which no
    /// completion follows (`lease_events::released_send_ended`). An end
    /// that read no statement took the whole prompt out of the count.
    ///
    /// `None` for an end that no dispatch came ahead of, which ends no
    /// send, for a record that keeps no statement or keeps a miss, which
    /// credits nothing, and for a side kept from its profile
    /// ([`LeaseRecord::untold`]), whose dispatch no count takes: each is
    /// lent the pick it was. A pair's words ask at the prefill's dispatch
    /// alone ([`Self::with_held_pair`]).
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

    /// The targets of a pair's pick as its record keeps them, lent with
    /// the dispatch that is the issue of a decode side no call issued
    /// ([`Self::with_held_pair`]), and with an issue told again
    /// (`Sides::with_issues`): every target's two workers and their ranks,
    /// the first pair alone stating the side's session verdict. The pick
    /// ends at the first target either side keeps none at.
    ///
    /// One target is named with no pair: the first, where the decode side
    /// went to another target. Such a side keeps no first target: the
    /// worker it went to stands in that one's place
    /// ([`DecodeSide::target`]). The first target then bears no pair, as
    /// the target of a prefill's dispatch said behind that move bears
    /// none, and no pair states the verdict: a claim names the first
    /// decode alone. So a prefill whose issue is told again beside such a
    /// side reads its own target at its lease's index. No word of the
    /// decode side goes under that pick: a side that went to a target was
    /// dispatched, and stands issued no more. So nothing asks that pick
    /// the decode side's word of who hears, which a pick states in its
    /// first pair (`Pick::decode_untold`).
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

    /// Each side's own word as a pick lent of a pair's lease states it
    /// ([`Self::with_held_pair`]): the prefill side's
    /// ([`LeaseRecord::untold`]), which the targets a pick starts from
    /// state ([`targets_under`]), the pick of no target under that word,
    /// and what each pair says of `decode`'s ([`DecodeSide::untold`]).
    ///
    /// No pair lent says the canary's bit ([`DecodePlacing::under_canary`]).
    /// The memory store keeps a pair's word of its canary for the pair's
    /// decode call alone, and no record here holds it.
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

/// The pick lent with a single's lease ([`Sides::with_held_single`]) and
/// with a word of a pair's prefill side ([`Sides::with_held_pair`]): no
/// target, under no trace. A file keeps of a single's pick the workers a
/// dispatch names by its index, and lists none of them for a word: no word
/// of a single carries its pick to a stage. The release of a prefill whose
/// decode stands chosen is lent the decode side's first target in its place,
/// and so is a release that names no side and ends two live sides.
static EMPTY_PICK: Decision = lent_pick(Targets::new(), 0);

/// [`EMPTY_PICK`] for a lease whose request is kept from its profile
/// ([`LeaseRecord::untold`]): the pick says so, as the one a host that held
/// the decision lends.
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
    /// The store mints no id under the record's term: the term is not the
    /// store's own any more, is past the width an id carries it in, or its
    /// counter is spent (the contract's bounds: a term below 2^31 over a
    /// counter of 1 to 2^32 - 1). Equal terms say the term itself mints no
    /// more.
    Unminted { lease: u64, store: u64 },
    /// The file of the record's id is not settled yet: the id is of the
    /// store's term from a block of the counter that no file claimed, or
    /// of a term the store can still take. No decider minted it, and the
    /// block's claim would name its file anew with the lease on file. The
    /// same id is taken once a claim settles its file. A store of one
    /// file refuses none by it: there every id names that file.
    Unclaimed,
    /// A side the decision issues is no member of the store: the
    /// decision's world does not list that side's worker, and neither
    /// does the store's slower lookup, in its table of joined members
    /// and in its standing world. A controller's issuer answers
    /// so with nothing filed and no id minted. A single's pick and either
    /// side of a pair that is issued are answered so where the store
    /// stands under the decision's term, and a decode call's pick where
    /// the call's lease still takes a decode. It picked a worker object
    /// that no row stands for. One stands inside a removal, behind the
    /// store's write and ahead of the object's end: a decision whose world
    /// is older than the worker's first build can still pick it there. One
    /// stands too where the store's table was written around the holder
    /// of the worker objects. No public door of the store's leases answers
    /// so.
    NoMember,
}
