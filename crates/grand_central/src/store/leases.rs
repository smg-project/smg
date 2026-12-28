#[cfg(feature = "controller")]
use std::time::Duration;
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
    Issued,
    Dispatched {
        at: Instant,
    },
    Completed,
    Released(ReleaseReason),
    /// A pair's decode side before its issue: it books no count and has no dispatch deadline.
    /// A lease record's own state is never this.
    Chosen,
}

impl LeaseState {
    /// Whether this is a pair's decode side chosen but not yet issued ([`LeaseState::Chosen`]).
    pub const fn is_chosen(self) -> bool {
        matches!(self, Self::Chosen)
    }

    /// Whether the lease is issued or dispatched, so a later frame can still move it.
    pub const fn is_live(self) -> bool {
        matches!(self, Self::Issued | Self::Dispatched { .. })
    }

    pub const ISSUED: Self = Self::Issued;

    /// Whether the lease still waits for its dispatch.
    pub fn is_issued(self) -> bool {
        matches!(self, Self::Issued)
    }
}

/// A record's stated overlap, or a decode side's issue/re-issue in µs after its record's (capped
/// at `u32::MAX`, which only dates its end earlier). One slot holds all three: only a record
/// states an overlap, and a decode issued via `issue_decode` never replays via its prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PickExtra {
    Stated(Overlap),
    #[cfg(feature = "controller")]
    After([u8; 4]),
    #[cfg(feature = "controller")]
    Reissued([u8; 4]),
}

impl Default for PickExtra {
    fn default() -> Self {
        Self::Stated(Overlap::NONE)
    }
}

/// Kept inline: a record is filed inside a decision's clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PickRecord {
    /// `WorkerId(0)` is no target.
    rest: [WorkerId; MAX_TARGETS - 1],
    ranks: [u16; MAX_TARGETS],
    stated: PickExtra,
    /// The marks are a bit each, in one byte, so the record stays 40 bytes.
    #[cfg(feature = "controller")]
    marks: u8,
    /// One more than the whole [`WAIT_UNIT`]s from the receipt of the lease's ask to its issue,
    /// `u8::MAX` for any longer wait, and 0 where no decision stated it.
    #[cfg(feature = "controller")]
    waited: u8,
}

/// The longest answer wait a gateway can be configured with, 50 ms, is fewer than `u8::MAX` of them.
#[cfg(feature = "controller")]
const WAIT_UNIT: Duration = Duration::from_micros(256);

impl PickRecord {
    #[cfg(feature = "controller")]
    const BOOKED: u8 = 1;
    #[cfg(feature = "controller")]
    const UNTAKEN: u8 = 1 << 1;
    #[cfg(feature = "controller")]
    const ISSUE_COUNTED: u8 = 1 << 2;
    #[cfg(feature = "controller")]
    const REPLAYED: u8 = 1 << 3;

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

    #[cfg(feature = "controller")]
    pub(crate) const fn booked(&self) -> bool {
        self.marks & Self::BOOKED != 0
    }

    #[cfg(feature = "controller")]
    pub(crate) const fn untaken(&self) -> bool {
        self.marks & Self::UNTAKEN != 0
    }

    #[cfg(feature = "controller")]
    fn leave_untaken(&mut self) {
        self.marks |= Self::UNTAKEN;
    }

    /// If true, the send was counted at the issue, so its dispatch to the pick's first target tells
    /// the counts nothing.
    #[cfg(feature = "controller")]
    pub(crate) const fn issue_counted(&self) -> bool {
        self.marks & Self::ISSUE_COUNTED != 0
    }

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

    /// What a pair's decode side keeps of the pick `targets`: the decode of each target behind the
    /// first and every target's decode rank.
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

    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) fn stating(mut self, stated: Overlap) -> Self {
        self.stated = PickExtra::Stated(stated);
        self
    }

    fn at(&self, booked: WorkerId, own: u8, index: u8) -> Option<(WorkerId, u16)> {
        let place = usize::from(index);
        let rank = *self.ranks.get(place)?;
        if index == own {
            return Some((booked, rank));
        }
        // A side books the pick's first target at its issue: the others stand behind it.
        let id = *self.rest.get(place.checked_sub(1)?)?;
        (id != WorkerId(0)).then_some((id, rank))
    }
}

#[cfg(feature = "controller")]
impl PickRecord {
    const RESTORED: u8 = 1 << 4;
    const LISTED: u8 = 1 << 5;

    pub(crate) const fn restored(&self) -> bool {
        self.marks & Self::RESTORED != 0
    }

    #[must_use]
    pub(crate) const fn as_restored(mut self) -> Self {
        self.marks |= Self::RESTORED;
        self
    }

    /// A `Hello` listed the lease with a side sent: its answer arrived, so no retry ends it.
    pub(crate) const fn listed(&self) -> bool {
        self.marks & Self::LISTED != 0
    }

    #[must_use]
    pub(crate) const fn as_listed(mut self) -> Self {
        self.marks |= Self::LISTED;
        self
    }

    #[must_use]
    pub(crate) fn having_waited(mut self, waited: Duration) -> Self {
        let units = waited.as_micros() / WAIT_UNIT.as_micros();
        self.waited = u8::try_from(units + 1).unwrap_or(u8::MAX);
        self
    }

    /// Whether the lease's ask waited for `span` or longer; `None` where the wait on record is too
    /// coarse to say.
    pub(crate) fn waited_for(&self, span: Duration) -> Option<bool> {
        let whole = WAIT_UNIT * u32::from(self.waited.saturating_sub(1));
        if span <= whole {
            return Some(true);
        }
        let known = self.waited != 0 && self.waited != u8::MAX;
        (known && span >= whole + WAIT_UNIT).then_some(false)
    }

    pub(crate) const fn issued_after(&self) -> u64 {
        match self.stated {
            PickExtra::After(bytes) => u32::from_le_bytes(bytes) as u64,
            PickExtra::Stated(_) | PickExtra::Reissued(_) => 0,
        }
    }

    pub(crate) fn set_issued_after(&mut self, from: Instant, at: Instant) {
        let micros = at.saturating_duration_since(from).as_micros();
        if micros != 0 {
            self.stated = PickExtra::After(u32::try_from(micros).unwrap_or(u32::MAX).to_le_bytes());
        }
    }
}

#[cfg(feature = "controller")]
const _: () = {
    const MARKS: [u8; 6] = [
        PickRecord::BOOKED,
        PickRecord::UNTAKEN,
        PickRecord::ISSUE_COUNTED,
        PickRecord::REPLAYED,
        PickRecord::RESTORED,
        PickRecord::LISTED,
    ];
    let (mut seen, mut at) = (0_u8, 0);
    while at < MARKS.len() {
        assert!(MARKS[at].is_power_of_two() && seen & MARKS[at] == 0);
        seen |= MARKS[at];
        at += 1;
    }
};

/// Closed like [`LeaseRecord`]: a store's door takes one whole, and each writer states every field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a store's door takes one whole, and each writer states every field"
)]
pub struct DecodeSide {
    pub target: WorkerId,
    pub picked: PickRecord,
    pub session: Session,
    pub session_verdict: SessionVerdict,
    pub state: LeaseState,
    pub tokens: u32,
    pub target_index: u8,
    pub untold: bool,
}

impl DecodeSide {
    /// The worker and the rank a `Dispatched` on the side names by its target `index`: the side's
    /// target at its own index, else the decode of the pick's target at that index.
    pub fn target_at(&self, index: u8) -> Option<(WorkerId, u16)> {
        self.picked.at(self.target, self.target_index, index)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn untaken_at(&mut self, index: u8) {
        if self.target_at(index).is_none() {
            self.picked.leave_untaken();
        }
    }

    /// A told, issued decode filed again by its own dispatch to the pick's first target, or by its
    /// prefill's dispatch, ends the send that `lease_words::issued_again` counted at that dispatch.
    #[cfg(feature = "controller")]
    pub(crate) fn replayed(mut self, side: Side, index: u8, from: Instant, at: Instant) -> Self {
        if self.untold || !self.state.is_issued() {
            return self;
        }
        if side == Side::Decode && index == 0 {
            self.picked.marks |= PickRecord::REPLAYED;
        } else if side == Side::Prefill {
            if let Some(elapsed) = at.checked_duration_since(from) {
                let bytes = u32::try_from(elapsed.as_micros())
                    .unwrap_or(u32::MAX)
                    .to_le_bytes();
                self.picked.stated = PickExtra::Reissued(bytes);
            }
        }
        self
    }

    #[cfg(feature = "controller")]
    pub(crate) fn replayed_at(self) -> Option<Instant> {
        if let LeaseState::Dispatched { at } = self.state {
            return (self.picked.marks & PickRecord::REPLAYED != 0).then_some(at);
        }
        None
    }

    #[cfg(feature = "controller")]
    pub(crate) fn reissued_at(self, issued_at: Instant) -> Option<Instant> {
        if self.target_index != 0 {
            return None;
        }
        let PickExtra::Reissued(bytes) = self.picked.stated else {
            return None;
        };
        let micros = u64::from(u32::from_le_bytes(bytes));
        issued_at.checked_add(Duration::from_micros(micros))
    }

    /// A dispatch on the side settles its session's claim by the side's own verdict, never the
    /// prefill's.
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

/// It names no worker: the side's own target is the one place its worker is read ([`Sides`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct DecodeMark;

/// One lease as the store holds it: a single's whole, or the prefill part of a pair's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a store's door takes one whole, and each writer states every field"
)]
pub struct LeaseRecord {
    pub lease: Lease,
    pub gateway: GatewayId,
    pub request: u64,
    pub target: WorkerId,
    pub picked: PickRecord,
    pub decode: Option<DecodeMark>,
    /// No replication entry or wire carries it: a lease a controller restores from a gateway's
    /// `Hello` pages reads as one its profile was told of.
    pub untold: bool,
    pub term: u64,
    pub issued_at: Instant,
    /// Past it, an issued side is released as abandoned. A decode side issued with its prefill has
    /// it written anew at each deadline while that prefill is dispatched, and once after its end.
    pub dispatch_deadline: Instant,
    pub state: LeaseState,
}

impl LeaseRecord {
    /// `None` also for the pick's first target once a dispatch moved the lease, since the record
    /// keeps the target it books in its place.
    pub fn target_at(&self, index: u8) -> Option<(WorkerId, u16)> {
        self.picked.at(self.target, self.lease.target_index, index)
    }

    /// It names the worker the record books ([`Lease::booked`]), whatever the lease on file names.
    fn own(&self) -> Lease {
        Lease {
            booked: self.target,
            ..self.lease
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn untaken_at(&mut self, index: u8) {
        if self.target_at(index).is_none() {
            self.picked.leave_untaken();
        }
    }
}

/// The record is closed: a store builds it as its answer, so a part that joins stops each store's
/// build until the store states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_structs,
    reason = "closed by its doc: a store builds it as its answer and states every part"
)]
pub struct Sides {
    pub record: LeaseRecord,
    pub decode: Option<DecodeSide>,
}

impl Sides {
    /// The worker and the rank a `Dispatched` on `side` names by its target `index`: on a pair's
    /// decode side the decode of that target, else [`LeaseRecord::target_at`].
    pub fn target_of(&self, side: Side, index: u8) -> Option<(WorkerId, u16)> {
        match self.decode {
            Some(decode) if side == Side::Decode => decode.target_at(index),
            _ => self.record.target_at(index),
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn place_of(&self, page: &Self, side: Side) -> Option<u8> {
        let index = |sides: &Self| match sides.decode {
            Some(decode) if side == Side::Decode => decode.target_index,
            _ => sides.record.lease.target_index,
        };
        let named = page.target_of(side, index(page))?;
        let held = index(self);
        if self.target_of(side, held) == Some(named) {
            return Some(held);
        }
        let mut places = 0..u8::try_from(MAX_TARGETS).unwrap_or(u8::MAX);
        places.find(|&at| self.target_of(side, at) == Some(named))
    }

    /// The lease on `side` and that side's state; a pair's lease answers `None` for a side other
    /// than prefill or decode.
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

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn filed_again_by(&self, said: Said) -> Option<Instant> {
        let Said::Dispatched(dispatch, at) = said else {
            return None;
        };
        let abandoned = |state| state == LeaseState::Released(ReleaseReason::Abandoned);
        let named = match (dispatch.side, self.decode) {
            (Side::Decode, Some(decode)) => {
                abandoned(decode.state)
                    || (decode.state.is_chosen() && abandoned(self.record.state))
            }
            (Side::Prefill, _) | (_, None) => abandoned(self.record.state),
            _ => false,
        };
        named.then_some(at)
    }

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

    /// Calls `told` with a single's lease for `said` as a host holding its decision would lend it
    /// ([`HeldDecision`]); `None` for a pair's lease or a dispatch to no recorded target.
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

    /// Calls `told` with a pair's lease as a host holding its decision would lend it
    /// ([`HeldDecision`]), its parts as they stood before `said`; does nothing for a single's.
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
        let prefill = record
            .target_at(lease.target_index)
            .unwrap_or((record.target, 0));
        let stands = decode
            .target_at(decode.target_index)
            .unwrap_or((decode.target, 0));
        let issued_on = match decode.session_verdict {
            SessionVerdict::Claimed(first) => first,
            _ => decode.target,
        };
        let issued_at = decode
            .target_at(0)
            .filter(|&(id, _)| id == issued_on)
            .unwrap_or((issued_on, 0));
        let (untold, empty, placing) = self.words(decode);
        let verdict = DecodeVerdict::of(decode.session_verdict);
        let first_alone = |first: (WorkerId, u16)| {
            let verdict = if first.0 == issued_on {
                verdict
            } else {
                DecodeVerdict::NONE
            };
            let mut targets = targets_under(untold);
            targets.push(pair_target(prefill, Some(first), verdict, placing));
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
                    Side::Decode if paired.is_some() && side.chosen => {
                        let pick = lent_pick(self.pick_on_file(decode), lease.generation);
                        lend(&pick, index, target, said);
                    }
                    Side::Decode if paired.is_some() => {
                        lend(&first_alone(issued_at), index, target, said);
                    }
                    _ => {}
                }
                return;
            }
            Said::Completed(outcome) => Some(outcome.side),
            Said::Released(named, _) => named,
        };
        let ends = |side| named.is_none_or(|named| named == side);
        let of = |side| match said {
            Said::Released(_, reason) => Said::Released(Some(side), reason),
            said => said,
        };
        let target = pair_target(prefill, Some(stands), DecodeVerdict::NONE, placing);
        let ends_prefill = ends(Side::Prefill) && record.state.is_live();
        let named_chosen = side.chosen && matches!(said, Said::Released(Some(Side::Decode), _));
        let ends_decode = ends(Side::Decode) && (decode.state.is_live() || named_chosen);
        if ends_prefill && ends_decode {
            // Lent once, as said: the session table then hears both sides ahead of any stage.
            let pick = first_alone(stands);
            lend(&pick, lease.target_index, target, said);
            return;
        }
        if ends_prefill {
            let leaves = side.chosen && matches!(said, Said::Released(..));
            let pick = leaves.then(|| first_alone(stands));
            let pick = pick.as_ref().unwrap_or(empty);
            lend(pick, lease.target_index, target, of(Side::Prefill));
        }
        if ends_decode {
            // A release names the worker the side stands on, so behind a move it states no claim; a
            // completion names the decode the side was issued on and states the claim.
            let first = match said {
                Said::Released(..) => stands,
                _ => issued_at,
            };
            let pick = first_alone(first);
            lend(&pick, decode.target_index, target, of(Side::Decode));
        }
    }

    #[inline]
    fn stating(&self, said: Said) -> Option<Decision> {
        #[cfg(feature = "controller")]
        let stated = match self.record.picked.stated {
            PickExtra::Stated(stated) => stated,
            PickExtra::After(_) | PickExtra::Reissued(_) => Overlap::NONE,
        };
        #[cfg(not(feature = "controller"))]
        let PickExtra::Stated(stated) = self.record.picked.stated;
        let holds = stated.blocks != 0 && !self.record.untold;
        let reads = holds
            && (matches!(said, Said::Dispatched(..))
                || matches!(self.record.state, LeaseState::Dispatched { .. }));
        reads.then(|| {
            let mut targets = Targets::new();
            targets.state(stated);
            lent_pick(targets, 0)
        })
    }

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

    /// No pair says the canary's bit: the memory store keeps a pair's canary for its decode call
    /// alone.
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

const fn targets_under(untold: bool) -> Targets {
    if untold {
        Targets::untold()
    } else {
        Targets::new()
    }
}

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

static EMPTY_PICK: Decision = lent_pick(Targets::new(), 0);

static UNTOLD_PICK: Decision = lent_pick(Targets::untold(), 0);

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
    /// The issuer has not noticed it lost, or this replica has not noticed it won.
    TermAhead { lease: u64, store: u64 },
    /// The (gateway, lease id) pair is on file already.
    Duplicate,
    /// Equal terms say the term itself mints no more.
    Unminted { lease: u64, store: u64 },
    /// The id's file is not settled yet; the lease is taken once a claim settles it. A store of one
    /// file never refuses so.
    Unclaimed,
    /// Controller only: neither the decision's world nor the store lists a side's worker, the store
    /// at the decision's term or a decode call's lease still taking a decode. No id minted.
    NoMember,
}
