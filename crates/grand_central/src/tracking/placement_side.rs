//! One side of a placed request, kept by its host from send to end; a pair's sides may share their
//! placement behind a lock that nothing asked under decode_again may take.

use std::{any::Any, fmt, sync::Arc, time::Instant};
#[cfg(feature = "follower")]
use std::{future::Future, time::Duration};

use parking_lot::Mutex;
use smg_worker::identity::basic::{GuardKept, Worker, WorkerLoadGuard};
#[cfg(feature = "follower")]
use smg_worker::registry::Generation;

use super::{
    lease::{Outcome, ReleaseReason, Side, TransportClass},
    placed::{UnleasedCredit, UnleasedEnd},
    placement::Placement,
};
use crate::engine::{
    decision_engine::{DecisionRefused, DecodeRefused},
    fingerprint,
    framework::admission::booked,
    in_process::{GuardHold, InFlightDrop, InProcess},
    view::WorkerId,
    PlaceRequest, Unplaced,
};
#[cfg(feature = "follower")]
use crate::{
    engine::{DecodeAsked, GivenUp},
    worker_host::Objects,
};

/// One side of a placed request, kept by its host from its send to its end ([`Placement::sides`]).
pub struct PlacementSide {
    side: Side,
    recheck_in_flight: bool,
    takes_tokens: bool,
    profile: &'static str,
    kept: Kept,
}

enum Kept {
    Own(Of),
    Told(Arc<Mutex<Told>>),
}

enum Of {
    Whole(Placement<'static>),
    Shared(Arc<Mutex<Pair>>),
}

struct Pair {
    placement: Placement<'static>,
    held_end: Option<End>,
    decode_key: Option<Box<str>>,
    /// `0` for no key; `None` where unsaid.
    counted: Option<u64>,
}

#[derive(Clone, Copy)]
struct End {
    at: Instant,
    outcome: Option<Outcome>,
}

struct Told {
    side: Side,
    of: Of,
    reported: Option<End>,
    tokens_in: u32,
    tokens_out: u32,
    tokens_cached: u32,
    /// The least time to a first token a reader stated, in microseconds, and that token's read.
    first_token: Option<(u32, Instant)>,
    dropped: Option<Instant>,
}

fn say(placement: &mut Placement<'static>, side: Side, end: End) {
    if let Some(outcome) = end.outcome {
        placement.reported(side, outcome, end.at);
        return;
    }
    #[cfg(feature = "follower")]
    placement.tell(side, None);
    let Some(held) = placement.held.guard_mut() else {
        return;
    };
    match side {
        Side::Decode => held.released_decode(ReleaseReason::Abandoned, end.at),
        _ => held.released_prefill(ReleaseReason::Abandoned, end.at),
    }
}

impl Pair {
    fn end_held_prefill(&mut self) {
        if let Some(end) = self.held_end.take() {
            say(&mut self.placement, Side::Prefill, end);
        }
    }

    fn ended(&mut self, side: Side, end: End) {
        if side != Side::Decode {
            if let (Some(_), Some(held)) = (end.outcome, self.placement.held.guard_mut()) {
                held.dispatched(end.at);
            }
        }
        let lease = self.placement.held.guard();
        if side != Side::Decode && lease.is_some_and(|held| held.end_takes_decode()) {
            self.held_end = Some(end);
            return;
        }
        say(&mut self.placement, side, end);
        if side == Side::Decode {
            self.end_held_prefill();
        }
    }
}

impl Of {
    fn sent(&mut self, side: Side) {
        match self {
            Self::Whole(placement) => placement.sent(side),
            Self::Shared(pair) => {
                let mut pair = pair.lock();
                pair.placement.sent(side);
                if side == Side::Decode {
                    pair.end_held_prefill();
                }
            }
        }
    }

    fn decode_again(
        &mut self,
        side: Side,
        request: &PlaceRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Unplaced> {
        let (Side::Decode, Self::Shared(pair)) = (side, &*self) else {
            let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
            return Err(Unplaced::Refused(refused));
        };
        let mut pair = pair.lock();
        let counted = pair.counted;
        let (decode, key) = pair.placement.decode_taken(request, counted)?;
        let decode = Arc::clone(decode);
        pair.decode_key = key.map(Box::from);
        pair.end_held_prefill();
        Ok(decode)
    }

    fn decode_key(&self) -> Option<Box<str>> {
        match self {
            Self::Whole(_) => None,
            Self::Shared(pair) => pair.lock().decode_key.take(),
        }
    }

    fn counted_under(&self, key: Option<&str>) {
        if let Self::Shared(pair) = self {
            let key = key.map_or(0, |key| fingerprint(key.as_bytes()));
            pair.lock().counted = Some(key);
        }
    }

    fn owes(&self) -> bool {
        match self {
            Self::Whole(placement) => placement.owes_events(),
            Self::Shared(pair) => pair.lock().placement.owes_events(),
        }
    }

    fn decode_chosen(&self) -> bool {
        match self {
            Self::Whole(placement) => placement.decode_chosen(),
            Self::Shared(pair) => pair.lock().placement.decode_chosen(),
        }
    }

    fn reads_in_flight(&self) -> bool {
        match self {
            Self::Whole(_) => false,
            Self::Shared(pair) => pair.lock().placement.reads_in_flight(),
        }
    }

    fn in_flight_target(&self) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        match self {
            Self::Whole(placement) => placement.in_flight_target(),
            Self::Shared(pair) => pair.lock().placement.in_flight_target(),
        }
    }

    /// [`PlacementSide::in_flight_booking_key`].
    fn in_flight_booking_key(&self) -> Option<(&'static InProcess, booked::Key)> {
        match self {
            Self::Whole(placement) => placement.in_flight_booking_key(),
            Self::Shared(pair) => pair.lock().placement.in_flight_booking_key(),
        }
    }

    fn dispatch_deadline(&self) -> Option<Instant> {
        match self {
            Self::Whole(placement) => placement.dispatch_deadline(),
            Self::Shared(_) => None,
        }
    }

    fn ended(&mut self, side: Side, end: End) {
        match self {
            Self::Whole(placement) => say(placement, side, end),
            Self::Shared(pair) => pair.lock().ended(side, end),
        }
    }
}

impl Drop for Told {
    fn drop(&mut self) {
        let Some(at) = self.dropped else {
            return;
        };
        let mut end = self.reported.unwrap_or(End { at, outcome: None });
        if let Some(outcome) = &mut end.outcome {
            outcome.tokens_in = outcome.tokens_in.saturating_add(self.tokens_in);
            outcome.tokens_out = outcome.tokens_out.saturating_add(self.tokens_out);
            outcome.tokens_cached = outcome.tokens_cached.saturating_add(self.tokens_cached);
        }
        if let Some((ttft_micros, read_at)) = self.first_token {
            let outcome = end
                .outcome
                .get_or_insert_with(|| Outcome::reported(0, TransportClass::Cancelled));
            if outcome.ttft_micros == 0 {
                outcome.ttft_micros = ttft_micros;
                end.at = end.at.max(read_at);
            }
        }
        self.of.ended(self.side, end);
    }
}

impl Placement<'static> {
    /// The placement split into the sides its host sends: that of [`Placement::worker`] (a single
    /// request or a pair's prefill) and, where it names a decode worker, a pair's decode side.
    #[must_use]
    #[inline(always)]
    pub fn sides(self) -> (PlacementSide, Option<PlacementSide>) {
        if self.decode.is_some() {
            return self.pair_sides();
        }
        let profile = self.profile;
        let (_, told, takes_tokens) = self.shared();
        if !told {
            // One expression, so a build can write the side where it is returned; handed through a
            // call, the placement is copied at each step.
            let whole = PlacementSide {
                side: Side::Single,
                recheck_in_flight: false,
                takes_tokens: false,
                profile,
                kept: Kept::Own(Of::Whole(self)),
            };
            return (whole, None);
        }
        let whole = PlacementSide::told(Side::Single, profile, Of::Whole(self), takes_tokens);
        (whole, None)
    }

    #[inline]
    fn shared(&self) -> (bool, bool, bool) {
        let lease = self.held.guard();
        debug_assert!(
            lease.is_none_or(|held| held.pairs() == self.decode.is_some()),
            "a leased placement names a decode worker where it is a pair's, and nowhere else"
        );
        let leased = lease.is_some();
        let told = lease.is_some_and(|held| held.takes_end());
        #[cfg(feature = "follower")]
        if !told && self.encoders.owes_tell() {
            return (true, true, true);
        }
        if !told && self.encoders.counts_ended() {
            return (leased, true, false);
        }
        (leased, told, told)
    }

    pub(super) fn pair_sides(mut self) -> (PlacementSide, Option<PlacementSide>) {
        let profile = self.profile;
        let (leased, told, takes_tokens) = self.shared();
        let decode_profile = self.decode_profile.unwrap_or(profile);
        if !leased {
            let decode = self.decode.take().map(|worker| PlacementSide {
                side: Side::Decode,
                recheck_in_flight: false,
                takes_tokens: false,
                profile: decode_profile,
                kept: Kept::Own(Of::Whole(Self::alone(worker, decode_profile))),
            });
            let prefill = PlacementSide {
                side: Side::Prefill,
                recheck_in_flight: false,
                takes_tokens: false,
                profile,
                kept: Kept::Own(Of::Whole(self)),
            };
            return (prefill, decode);
        }
        let pair = Arc::new(Mutex::new(Pair {
            placement: self,
            held_end: None,
            decode_key: None,
            counted: None,
        }));
        let shared = Arc::clone(&pair);
        if !told {
            return (
                PlacementSide {
                    side: Side::Prefill,
                    recheck_in_flight: false,
                    takes_tokens: false,
                    profile,
                    kept: Kept::Own(Of::Shared(shared)),
                },
                Some(PlacementSide {
                    side: Side::Decode,
                    recheck_in_flight: false,
                    takes_tokens: false,
                    profile: decode_profile,
                    kept: Kept::Own(Of::Shared(pair)),
                }),
            );
        }
        let prefill = PlacementSide::told(Side::Prefill, profile, Of::Shared(shared), takes_tokens);
        let decode =
            PlacementSide::told(Side::Decode, decode_profile, Of::Shared(pair), takes_tokens);
        (prefill, Some(decode))
    }
}

impl PlacementSide {
    fn told(side: Side, profile: &'static str, of: Of, takes_tokens: bool) -> Self {
        let handles = Arc::new(Mutex::new(Told {
            side,
            of,
            reported: None,
            tokens_in: 0,
            tokens_out: 0,
            tokens_cached: 0,
            first_token: None,
            dropped: None,
        }));
        Self {
            side,
            recheck_in_flight: false,
            takes_tokens,
            profile,
            kept: Kept::Told(handles),
        }
    }

    pub(super) fn reads_in_flight(&self) -> bool {
        if self.side != Side::Prefill {
            return false;
        }
        match &self.kept {
            Kept::Own(of) => of.reads_in_flight(),
            Kept::Told(told) => told.lock().of.reads_in_flight(),
        }
    }

    pub(super) fn recheck_in_flight_on_drop(&mut self) {
        self.recheck_in_flight = true;
    }

    /// The label of the profile that picked this side, as its placement names it:
    /// [`Placement::profile`], and for a pair's decode side [`Placement::decode_profile`].
    #[must_use]
    pub fn profile(&self) -> &'static str {
        self.profile
    }

    /// A handle on this side's end, for whoever reads the side's answer ([`SideEnd::reported`]).
    #[must_use]
    pub fn side_end(&self) -> SideEnd {
        match &self.kept {
            Kept::Own(_) => SideEnd::default(),
            Kept::Told(told) => SideEnd(SideEndKind::told(Arc::clone(told), self.takes_tokens)),
        }
    }

    pub(super) fn in_flight_target(
        &self,
    ) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        if !matches!(self.side, Side::Single | Side::Prefill) {
            return None;
        }
        match &self.kept {
            Kept::Own(of) => of.in_flight_target(),
            Kept::Told(told) => told.lock().of.in_flight_target(),
        }
    }

    /// [`Placement::in_flight_booking_key`], for an unsent single or prefill placement.
    pub(super) fn in_flight_booking_key(&self) -> Option<(&'static InProcess, booked::Key)> {
        if !matches!(self.side, Side::Single | Side::Prefill) {
            return None;
        }
        match &self.kept {
            Kept::Own(of) => of.in_flight_booking_key(),
            Kept::Told(told) => told.lock().of.in_flight_booking_key(),
        }
    }

    pub(super) fn dispatch_deadline(&self) -> Option<Instant> {
        if self.side != Side::Single {
            return None;
        }
        match &self.kept {
            Kept::Own(of) => of.dispatch_deadline(),
            Kept::Told(told) => told.lock().of.dispatch_deadline(),
        }
    }

    /// This side of the request went out: its dispatch, said once ([`Placement::sent`]).
    pub fn sent(&mut self) {
        match &mut self.kept {
            Kept::Own(of) => of.sent(self.side),
            Kept::Told(told) => told.lock().of.sent(self.side),
        }
    }

    /// Where it answers `false`, [`Self::decode_again`] is refused by name with no decision made.
    #[must_use]
    pub fn decode_chosen(&self) -> bool {
        match &self.kept {
            Kept::Own(of) => of.decode_chosen(),
            Kept::Told(told) => told.lock().of.decode_chosen(),
        }
    }

    /// What `request` lends the decision is asked under the pair's lock and must leave the pair's
    /// sides and their handles alone; call it once the prefill side's send was said.
    pub fn decode_again(
        &mut self,
        request: &PlaceRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Unplaced> {
        match &mut self.kept {
            Kept::Own(of) => of.decode_again(self.side, request),
            Kept::Told(told) => told.lock().of.decode_again(self.side, request),
        }
    }

    pub(crate) fn decode_key(&self) -> Option<Box<str>> {
        match &self.kept {
            Kept::Own(of) => of.decode_key(),
            Kept::Told(told) => told.lock().of.decode_key(),
        }
    }

    /// Says the routing key the decode's load guard counts the request under, ahead of the side's
    /// decode call; `None` says a guard that counts under no key.
    pub(crate) fn counted_under(&self, key: Option<&str>) {
        match &self.kept {
            Kept::Own(of) => of.counted_under(key),
            Kept::Told(told) => told.lock().of.counted_under(key),
        }
    }
}

#[cfg(feature = "follower")]
impl PlacementSide {
    /// [`Placement::decode_asked`], the call of the pair's decode side: the first half of
    /// [`Self::decode_again`] for a host that runs under a controller.
    pub fn decode_asked<'k, G: Generation>(
        &self,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = DecodeAsked<'k, G>> + Send + use<'k, G> {
        self.decode_asked_with_cancel(objects, request, wait, None)
    }

    pub fn decode_asked_with_cancel<'k, G: Generation>(
        &self,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
        cancelled: Option<(Instant, fn(Instant))>,
    ) -> impl Future<Output = DecodeAsked<'k, G>> + Send + use<'k, G> {
        let call = |of: &Of| match (self.side, of) {
            (Side::Decode, Of::Shared(pair)) => {
                let mut pair = pair.lock();
                let (named, held) = (pair.placement.named, pair.placement.held.guard_mut());
                DecodeAsked::of(held, objects, request, wait, named)
            }
            _ => DecodeAsked::refused(objects, Some(DecodeRefused::NotChosen)),
        };
        let call = match &self.kept {
            Kept::Own(of) => call(of),
            Kept::Told(told) => call(&told.lock().of),
        };
        call.answered_with_cancel(cancelled)
    }

    /// [`Placement::decode_placed`], the call of the decode side after [`Self::decode_asked`].
    pub fn decode_placed<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Unplaced> {
        self.decode_placed_with(asked, request, &mut None)
    }

    /// [`Self::decode_placed`], and beside its answer why the call gave a pick up, as
    /// [`Placement::decode_placed_saying`] says it.
    pub fn decode_placed_saying<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> (Result<Arc<dyn Worker>, Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = self.decode_placed_with(asked, request, &mut gave_up);
        (placed, gave_up)
    }

    fn decode_placed_with<G: Generation>(
        &self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
        gave_up: &mut Option<GivenUp>,
    ) -> Result<Arc<dyn Worker>, Unplaced> {
        let side = self.side;
        let placed = |of: &Of| {
            let (Side::Decode, Of::Shared(pair)) = (side, of) else {
                let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
                return Err(Unplaced::Refused(refused));
            };
            let mut pair = pair.lock();
            let counted = pair.counted;
            let (decode, key) = asked.placed(&mut pair.placement, request, gave_up, counted)?;
            pair.decode_key = key.map(Box::from);
            pair.end_held_prefill();
            Ok(decode)
        };
        match &self.kept {
            Kept::Own(of) => placed(of),
            Kept::Told(told) => placed(&told.lock().of),
        }
    }
}

impl GuardKept for PlacementSide {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

impl Drop for PlacementSide {
    fn drop(&mut self) {
        match &mut self.kept {
            Kept::Own(Of::Whole(placement)) => {
                if self.recheck_in_flight {
                    if let Some((door, (worker, rank))) = placement.in_flight_unreported_target() {
                        InProcess::in_flight_guard_dropped(door, worker, rank);
                    }
                }
            }
            Kept::Own(Of::Shared(pair)) => {
                let target = {
                    let mut pair = pair.lock();
                    let owes = pair.placement.owes_events();
                    if owes {
                        let at = Instant::now();
                        pair.ended(self.side, End { at, outcome: None });
                    }
                    (self.side == Side::Prefill
                        && self.recheck_in_flight
                        && (!owes || pair.held_end.is_some())
                        && pair.placement.reads_in_flight())
                    .then(|| pair.placement.in_flight_target())
                    .flatten()
                };
                if let Some((door, (worker, rank), _)) = target {
                    InProcess::in_flight_guard_dropped(door, worker, rank);
                }
            }
            Kept::Told(told) => {
                let target = {
                    let mut locked = told.lock();
                    let owes = locked.of.owes();
                    if owes {
                        locked.dropped = Some(Instant::now());
                    }
                    let prefill_live = self.side == Side::Prefill
                        && self.recheck_in_flight
                        && locked.of.reads_in_flight();
                    // `Told::drop` rejudges only where it says an end right here: something is owed
                    // and no other handle holds `told`. A prefill can also defer its end for decode.
                    (prefill_live
                        || (self.recheck_in_flight && (!owes || Arc::strong_count(told) > 1)))
                        .then(|| locked.of.in_flight_target())
                        .flatten()
                };
                if let Some((door, (worker, rank), _)) = target {
                    InProcess::in_flight_guard_dropped(door, worker, rank);
                }
            }
        }
    }
}

impl fmt::Debug for PlacementSide {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlacementSide")
            .field("side", &self.side)
            .field("profile", &self.profile)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Default)]
enum SideEndKind {
    #[default]
    Empty,
    Told(Arc<Mutex<Told>>),
    CreditOnly(Arc<Mutex<Told>>),
    Unleased(Arc<UnleasedCredit>),
}

impl SideEndKind {
    fn told(told: Arc<Mutex<Told>>, takes_tokens: bool) -> Self {
        if takes_tokens {
            Self::Told(told)
        } else {
            Self::CreditOnly(told)
        }
    }
}

/// A handle on one side's end ([`PlacementSide::side_end`]): whoever reads the side's answer
/// reports through it how the side ended.
#[derive(Clone, Default)]
pub struct SideEnd(SideEndKind);

impl SideEnd {
    /// Whether the handle is empty: a report through it reaches nobody.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self.0, SideEndKind::Empty)
    }

    #[inline]
    fn takes_tokens(&self) -> bool {
        matches!(self.0, SideEndKind::Told(_))
    }

    fn told(&self) -> Option<&Arc<Mutex<Told>>> {
        match &self.0 {
            SideEndKind::Told(told) | SideEndKind::CreditOnly(told) => Some(told),
            SideEndKind::Empty | SideEndKind::Unleased(_) => None,
        }
    }

    /// The side ended with `outcome`, as this handle's holder read it, timed at this call; an empty
    /// handle does nothing.
    pub fn reported(&self, outcome: Outcome) {
        match &self.0 {
            SideEndKind::Unleased(c) => {
                c.mark_outcome(outcome.class == TransportClass::Ok);
            }
            SideEndKind::Told(told) | SideEndKind::CreditOnly(told) => {
                let at = Instant::now();
                told.lock().reported = Some(End {
                    at,
                    outcome: Some(outcome),
                });
            }
            SideEndKind::Empty => {}
        }
    }

    /// [`Self::reported`], except that a good outcome does not replace a failure already reported,
    /// for a side whose answer several readers tell.
    pub fn reported_unless_failed(&self, outcome: Outcome) {
        match &self.0 {
            SideEndKind::Unleased(c) => {
                c.mark_outcome(outcome.class == TransportClass::Ok);
            }
            SideEndKind::Told(told) | SideEndKind::CreditOnly(told) => {
                let at = Instant::now();
                let mut told = told.lock();
                let failed = told
                    .reported
                    .and_then(|end| end.outcome)
                    .is_some_and(|kept| kept.class != TransportClass::Ok);
                if failed && outcome.class == TransportClass::Ok {
                    return;
                }
                told.reported = Some(End {
                    at,
                    outcome: Some(outcome),
                });
            }
            SideEndKind::Empty => {}
        }
    }

    pub(crate) fn add_tokens(&self, tokens_in: u32, tokens_out: u32) {
        let SideEndKind::Told(told) = &self.0 else {
            return;
        };
        let mut told = told.lock();
        told.tokens_in = told.tokens_in.saturating_add(tokens_in);
        told.tokens_out = told.tokens_out.saturating_add(tokens_out);
    }

    pub(crate) fn add_cached_tokens(&self, tokens_cached: u32) {
        let SideEndKind::Told(told) = &self.0 else {
            return;
        };
        let mut told = told.lock();
        told.tokens_cached = told.tokens_cached.saturating_add(tokens_cached);
    }

    pub(crate) fn state_ttft(&self, dispatched_at: Instant, read_at: Instant) {
        let SideEndKind::Told(told) = &self.0 else {
            return;
        };
        let ttft = read_at.saturating_duration_since(dispatched_at);
        if ttft.is_zero() {
            return;
        }
        let micros = u32::try_from(ttft.as_micros()).unwrap_or(u32::MAX).max(1);
        let mut told = told.lock();
        if told.first_token.is_none_or(|(least, _)| micros < least) {
            told.first_token = Some((micros, read_at));
        }
    }
}

impl fmt::Debug for SideEnd {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SideEnd")
            .field("empty", &self.is_empty())
            .finish()
    }
}

/// A handle on one request's end: whoever reads the request's answer reports its status through
/// it ([`Self::report`]).
#[derive(Clone, Debug, Default)]
pub struct RequestEnd(SideEnd);

impl RequestEnd {
    pub(super) fn from_unleased(credit: Arc<UnleasedCredit>) -> Self {
        Self(SideEnd(SideEndKind::Unleased(credit)))
    }

    /// The handle on the end of the request `guard` counts.
    #[inline]
    pub fn of(guard: &WorkerLoadGuard) -> Self {
        if guard.kept().is_none() {
            return Self::default();
        }
        Self(kept_side_end(guard))
    }

    /// `answered` says whether the worker itself answered: whether the answer carries the worker's
    /// mark or is the route's refusal of a body the worker gave over the limit.
    #[inline]
    pub fn report(&self, status: u16, answered: impl FnOnce() -> bool) {
        if let SideEndKind::Unleased(c) = &self.0 .0 {
            c.mark_outcome(status < 400);
        } else if !self.0.is_empty() {
            reported(&self.0, status, answered());
        }
    }

    /// [`Self::report`] with the status and whether the worker answered worked out by `read`, which
    /// is asked only where the handle is not empty; `None` reports nothing.
    #[inline]
    pub fn report_with(&self, read: impl FnOnce() -> Option<(u16, bool)>) {
        if !self.0.is_empty() {
            if let Some((status, answered)) = read() {
                self.report(status, || answered);
            }
        }
    }

    /// A pair states its counts on its decode's end alone; a prompt counted on both ends would be
    /// taken twice.
    #[inline]
    pub fn add_tokens(&self, tokens_in: u32, tokens_out: u32) {
        self.0.add_tokens(tokens_in, tokens_out);
    }

    /// It is a part of the tokens `add_tokens` states as the request's, never a number beside them.
    #[inline]
    pub fn add_cached_tokens(&self, tokens_cached: u32) {
        self.0.add_cached_tokens(tokens_cached);
    }

    /// States the outcome's time to a first token ([`Outcome::ttft_micros`]): from the dispatch at
    /// `dispatched_at` to the first output token this handle's holder read at `read_at`.
    #[inline]
    pub fn state_ttft(&self, dispatched_at: Instant, read_at: Instant) {
        self.0.state_ttft(dispatched_at, read_at);
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether token counts added through this handle reach a consumer; [`Self::is_empty`] asks
    /// whether an outcome report does.
    #[inline]
    #[must_use]
    pub fn takes_tokens(&self) -> bool {
        self.0.takes_tokens()
    }

    /// A replica of `guard` that keeps the handle on `guard`'s end, so [`Self::of`] the replica
    /// answers the same request's end.
    #[inline(never)]
    pub fn kept_by_replica_of(guard: &WorkerLoadGuard) -> WorkerLoadGuard {
        let end = Self::of(guard);
        let target = end
            .0
            .told()
            .and_then(|told| {
                let locked = told.lock();
                matches!(locked.side, Side::Single | Side::Prefill)
                    .then(|| locked.of.in_flight_target())
                    .flatten()
            })
            .or_else(|| guard.kept_ref::<PlacementSide>()?.in_flight_target())
            .or_else(|| guard.kept_ref::<GuardedSide>()?.side.in_flight_target());
        let mut replica = guard.replicate();
        if let Some((door, (worker, rank), lease)) = target {
            let hook: Box<dyn GuardKept> =
                match InProcess::replica_guard_added(door, worker, rank, lease) {
                    Some(hold) => Box::new(hold),
                    None => Box::new(InFlightDrop::new(door, worker, rank)),
                };
            replica = replica.keeping_with_release(hook);
        } else if let Some(drop) = guard.kept_ref::<InFlightDrop>() {
            replica = replica.keeping_with_release(Box::new(drop.replicate()));
        }
        if end.0.is_empty() {
            replica
        } else {
            replica.keeping_with_release(Box::new(end))
        }
    }
}

struct SharedState {
    end: RequestEnd,
    ttft: RequestEnd,
    open: usize,
}

/// One request's end as several readers of its answers tell it: the streams of a batch, which is
/// one placement.
pub struct SharedEnd(Mutex<SharedState>);

impl SharedEnd {
    /// `end` for the readers of one request's answers.
    pub fn among(end: RequestEnd) -> Arc<Self> {
        Arc::new(Self(Mutex::new(SharedState {
            ttft: end.clone(),
            end,
            open: 0,
        })))
    }

    /// One more reader's share of the end. The readers counted are the
    /// ones that tell: a good end waits on each of them and on no other.
    pub fn reader(self: &Arc<Self>) -> Arc<Self> {
        self.0.lock().open += 1;
        Arc::clone(self)
    }

    /// One reader's part of the request's tokens, stated ahead of its own end
    /// ([`RequestEnd::add_tokens`]): added through the handle the readers still share.
    pub fn add_tokens(&self, tokens_in: u32, tokens_out: u32) {
        self.0.lock().end.add_tokens(tokens_in, tokens_out);
    }

    /// One reader's part of the request's cached tokens, stated ahead of its own end
    /// ([`RequestEnd::add_cached_tokens`]).
    pub fn add_cached_tokens(&self, tokens_cached: u32) {
        self.0.lock().end.add_cached_tokens(tokens_cached);
    }

    /// One reader's time to the request's first token, stated ahead of its own end
    /// ([`RequestEnd::state_ttft`]); the least time the readers state stands.
    pub fn state_ttft(&self, dispatched_at: Instant, read_at: Instant) {
        self.0.lock().ttft.state_ttft(dispatched_at, read_at);
    }

    /// The request's own handle for the first failure and for the last good end, the empty one for
    /// any other.
    pub fn take(&self, failed: bool) -> RequestEnd {
        let mut state = self.0.lock();
        state.open = state.open.saturating_sub(1);
        if state.open == 0 {
            state.ttft = RequestEnd::default();
        }
        if failed || state.open == 0 {
            std::mem::take(&mut state.end)
        } else {
            RequestEnd::default()
        }
    }
}

impl GuardKept for RequestEnd {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

/// Notifies `GuardHold::before_release` before the worker's load decrements, then drops the
/// placement side before the guard hold.
pub(super) struct GuardedSide {
    side: Box<PlacementSide>,
    hold: GuardHold,
}

impl GuardedSide {
    #[inline]
    pub(super) fn new(side: Box<PlacementSide>, hold: GuardHold) -> Self {
        Self { side, hold }
    }

    #[inline]
    fn side_end(&self) -> SideEnd {
        self.side.side_end()
    }
}

impl GuardKept for GuardedSide {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn before_release(&mut self) {
        self.hold.before_release();
    }

    fn release_with(&mut self, decrement: &mut dyn FnMut()) {
        self.hold.release_with(decrement);
    }
}

#[inline(never)]
fn kept_side_end(guard: &WorkerLoadGuard) -> SideEnd {
    if let Some(side) = guard.kept_ref::<PlacementSide>() {
        return side.side_end();
    }
    if let Some(guarded) = guard.kept_ref::<GuardedSide>() {
        return guarded.side_end();
    }
    if let Some(unleased) = guard.kept_ref::<UnleasedEnd>() {
        return SideEnd(
            unleased
                .credit
                .clone()
                .map_or(SideEndKind::Empty, SideEndKind::Unleased),
        );
    }
    guard
        .kept_ref::<RequestEnd>()
        .map_or_else(SideEnd::default, |end| end.0.clone())
}

#[inline(never)]
pub(super) fn reported(end: &SideEnd, status: u16, answered: bool) {
    end.reported_unless_failed(Outcome::reported(status, transport_class(status, answered)));
}

fn transport_class(status: u16, answered: bool) -> TransportClass {
    match status {
        ..400 => TransportClass::Ok,
        408 | 504 => TransportClass::Timeout,
        400..500 => TransportClass::ClientError,
        _ if answered => TransportClass::ServerError,
        _ => TransportClass::ConnectFailed,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/placement_side/tests.rs"]
mod tests;
