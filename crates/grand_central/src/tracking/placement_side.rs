//! A placement's sides: each side of a placed request as one owned value
//! its host keeps from that side's send to its end ([`Placement::sides`]).
//! A side says its dispatch by [`PlacementSide::sent`] and its end at its
//! drop: with no outcome reported, in the words a dropped [`Placement`]
//! says. Whoever reads the answer, often another task than the side's
//! holder, reports the outcome through a handle on the side's end
//! ([`PlacementSide::side_end`], [`SideEnd::reported`]); the end is said
//! once the side and every handle on it are gone.
//!
//! **The lock.** Where a pair's two sides share its placement
//! ([`Placement::sides`] says when), they share it behind a lock that only
//! they and their handles take, each for one call or one end; no other
//! request waits on it. The decode side holds it through
//! [`PlacementSide::decode_again`], so nothing that call asks of the
//! request (its rule, headers, ring, lists' admission
//! ([`PairLists::admission`](crate::engine::PairLists::admission)) and its
//! lists' workers' own calls, [`Worker::routing_state`] among them) may
//! send or drop a side of the pair, or report through or drop a handle on
//! a side's end: it would wait on the lock it is asked under.
//!
//! **The order.** In whatever order its host lets a pair's sides go, a
//! prefill's end, or its release where it never went out, that would take
//! the still-chosen decode with it is held back until the decode side's
//! send, the call that takes its decode again, or its own end. It is then
//! said as it stood when held, so the span a stage reads is the prefill's.

use std::{any::Any, fmt, sync::Arc, time::Instant};
#[cfg(feature = "follower")]
use std::{future::Future, time::Duration};

use parking_lot::Mutex;
use smg_worker::identity::basic::{GuardKept, Worker, WorkerLoadGuard};
#[cfg(feature = "follower")]
use smg_worker::registry::Generation;

use super::{
    lease::{Outcome, ReleaseReason, Side, TransportClass},
    placement::Placement,
};
use crate::engine::{
    decision_engine::{DecisionRefused, DecodeRefused},
    fingerprint,
    framework::admission::booked,
    in_process::{GuardHold, InProcess},
    view::WorkerId,
    PlaceRequest, Unplaced,
};
#[cfg(feature = "follower")]
use crate::{
    engine::{DecodeAsked, GivenUp},
    worker_host::Objects,
};

/// One side of a placed request, kept by its host from its send to its end
/// ([`Placement::sides`]). Its end is said once the side and every handle
/// on it ([`Self::side_end`]) are gone. With no outcome reported, a side
/// that never went out is released as abandoned, and one that went out ends
/// as class cancelled, spanning its dispatch to its drop. Where its
/// placement owes no event it says nothing and reads no clock. A pair's
/// chosen decode side that never went out says nothing (nothing was booked
/// for it); a pair's prefill side may say its word later (the module's order).
pub struct PlacementSide {
    side: Side,
    /// When set on an unlisted single placement under `sent.in_flight`, a drop
    /// that does not itself end the lease or send (a retained [`SideEnd`]
    /// handle, or an unleased placement that reports no end) rejudges the
    /// worker's live `sent.in_flight` members behind `worker.decrement_load()`.
    recheck_in_flight: bool,
    /// The label of the profile that picked this side.
    profile: &'static str,
    kept: Kept,
}

/// How a side keeps the placement it speaks of.
enum Kept {
    /// By itself: its document takes no end, so no handle reports one.
    Own(Of),
    /// With the handles on its end ([`SideEnd`]), behind the side's lock.
    Told(Arc<Mutex<Told>>),
}

/// The placement a side speaks of.
enum Of {
    /// A single request's, which its one side owns. Each side of a pair
    /// that holds no lease owns one too, of its own worker alone.
    Whole(Placement<'static>),
    /// A pair's that holds a lease, which its two sides share.
    Shared(Arc<Mutex<Pair>>),
}

/// A pair's one placement, as its two sides share it.
struct Pair {
    placement: Placement<'static>,
    /// The prefill side's last word, where it is held back for the decode
    /// side's: its end, or the release of a prefill that never went out.
    held_end: Option<End>,
    /// The key the decode call read where the first decision read another
    /// or none, kept until the load guard's holder takes it ([`PlacementSide::decode_key`]).
    decode_key: Option<Box<str>>,
    /// The fingerprint of the key the decode's load guard counts the request
    /// under, `0` for none ([`PlacementSide::counted_under`]); `None` where unsaid.
    counted: Option<u64>,
}

/// A side's end, as it is said: the outcome a handle reported and the
/// instant of that report, or no outcome and the instant the side was
/// dropped at.
#[derive(Clone, Copy)]
struct End {
    at: Instant,
    outcome: Option<Outcome>,
}

/// A side as it shares its placement with the handles on its end. Its
/// drop, when the side and every handle are gone, says the side's end.
struct Told {
    side: Side,
    of: Of,
    /// What a handle last reported.
    reported: Option<End>,
    /// The tokens the side's readers stated ([`SideEnd::add_tokens`]): the
    /// request's and its answer's, each summed.
    tokens_in: u32,
    tokens_out: u32,
    /// The cached part of the request's tokens, as the side's readers
    /// stated it ([`SideEnd::add_cached_tokens`]), summed.
    tokens_cached: u32,
    /// The least time to a first token a reader stated, in microseconds,
    /// and that token's read ([`SideEnd::state_ttft`]).
    first_token: Option<(u32, Instant)>,
    /// The instant the side was dropped at, where its placement still owed
    /// an event then.
    dropped: Option<Instant>,
}

/// Says `side`'s end of `placement` as `end` states it. An outcome goes
/// the way [`Placement::ended`] takes. With none the side is given up in
/// the words of a dropped placement, a single request's one side as a
/// pair's prefill ([`DecisionGuard::released_prefill`](super::DecisionGuard)).
fn say(placement: &mut Placement<'static>, side: Side, end: End) {
    if let Some(outcome) = end.outcome {
        placement.reported(side, outcome, end.at);
        return;
    }
    // A controller the placement tells hears nothing of an end with no
    // outcome, and the placement owes it that end no more.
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
    /// Says the prefill's word where it is held back, as it stood when it
    /// was held.
    fn end_held_prefill(&mut self) {
        if let Some(end) = self.held_end.take() {
            say(&mut self.placement, Side::Prefill, end);
        }
    }

    /// `side`'s end. A prefill's end or release that would take the chosen
    /// decode with it is held back, and said behind the decode's word. An
    /// outcome says its side went out: a prefill's unsaid send is said first,
    /// at the report's instant ([`Placement::ended`]), so it is held back
    /// like any sent prefill. A decode's end says its own send.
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
    /// [`PlacementSide::sent`], for `side`.
    fn sent(&mut self, side: Side) {
        match self {
            Self::Whole(placement) => placement.sent(side),
            Self::Shared(pair) => {
                let mut pair = pair.lock();
                pair.placement.sent(side);
                // The decode no longer stands chosen: a prefill's end or
                // release that waited for this word is said behind it.
                if side == Side::Decode {
                    pair.end_held_prefill();
                }
            }
        }
    }

    /// [`PlacementSide::decode_again`], for `side`.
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
        // The key the call read where the first decision read another: the
        // decode's load guard counts the request under it from here.
        pair.decode_key = key.map(Box::from);
        // The decode no longer stands chosen: a prefill's end that waited
        // for this side's word is said behind the decode the call took.
        pair.end_held_prefill();
        Ok(decode)
    }

    /// [`PlacementSide::decode_key`].
    fn decode_key(&self) -> Option<Box<str>> {
        match self {
            Self::Whole(_) => None,
            Self::Shared(pair) => pair.lock().decode_key.take(),
        }
    }

    /// [`PlacementSide::counted_under`].
    fn counted_under(&self, key: Option<&str>) {
        if let Self::Shared(pair) = self {
            let key = key.map_or(0, |key| fingerprint(key.as_bytes()));
            pair.lock().counted = Some(key);
        }
    }

    /// Whether the placement still owes an event.
    fn owes(&self) -> bool {
        match self {
            Self::Whole(placement) => placement.owes_events(),
            Self::Shared(pair) => pair.lock().placement.owes_events(),
        }
    }

    /// [`PlacementSide::decode_chosen`].
    fn decode_chosen(&self) -> bool {
        match self {
            Self::Whole(placement) => placement.decode_chosen(),
            Self::Shared(pair) => pair.lock().placement.decode_chosen(),
        }
    }

    /// [`PlacementSide::in_flight_target`].
    fn in_flight_target(&self) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        match self {
            Self::Whole(placement) => placement.in_flight_target(),
            Self::Shared(_) => None,
        }
    }

    /// [`PlacementSide::in_flight_booking_key`].
    fn in_flight_booking_key(&self) -> Option<(&'static InProcess, booked::BookingKey)> {
        match self {
            Self::Whole(placement) => placement.in_flight_booking_key(),
            Self::Shared(_) => None,
        }
    }

    /// `side`'s end, as `end` states it.
    fn ended(&mut self, side: Side, end: End) {
        match self {
            Self::Whole(placement) => say(placement, side, end),
            Self::Shared(pair) => pair.lock().ended(side, end),
        }
    }
}

impl Drop for Told {
    /// The side's end, once the side and every handle on it are gone: with
    /// the outcome last reported, or at the instant the side was dropped
    /// at. A reported outcome carries the tokens the side's readers stated,
    /// added to what its reporter wrote there, and the time to a first token
    /// they stated where its reporter wrote none; an unreported side ends
    /// with a cancel carrying that time alone, or with no outcome. An end
    /// that carries a stated time spans that token's read. Nothing is said
    /// where the placement owed no event at that drop.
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
    /// The placement as the sides its host sends, each kept with that side's
    /// send: the side of [`Placement::worker`] (a single request's, or a
    /// pair's prefill) and, where it names a decode worker, a pair's decode
    /// side. A side names no worker: read the placement's workers first and
    /// leave them as placed (a debug build stops where a leased placement
    /// names a decode worker and its lease is not a pair's, or the reverse).
    /// A pair's sides share its one placement under a lease, or where it
    /// still tells its controller a side's end (`Asked::place`); with
    /// neither, they owe the engine nothing. Each side also shares it with
    /// its handles ([`PlacementSide::side_end`]), one allocation a side, where it tells, or
    /// under a lease where the document it was decided under takes an end (a stage, a rate
    /// limit of tokens, a load limit's count of sends).
    #[must_use]
    #[inline(always)]
    pub fn sides(self) -> (PlacementSide, Option<PlacementSide>) {
        if self.decode.is_some() {
            return self.pair_sides();
        }
        let profile = self.profile;
        if !self.shared().1 {
            // One expression, so that a build can write the side where
            // it is returned. Handed through a call, the placement is
            // copied at each step on the way.
            let whole = PlacementSide {
                side: Side::Single,
                recheck_in_flight: false,
                profile,
                kept: Kept::Own(Of::Whole(self)),
            };
            return (whole, None);
        }
        let whole = PlacementSide::told(Side::Single, profile, Of::Whole(self));
        (whole, None)
    }

    /// Whether a pair's two sides share the placement, and whether each
    /// side shares it with the handles on its end: the first under a lease,
    /// the second under a document that takes an end, and both where the
    /// placement still tells its controller a side's end.
    #[inline]
    fn shared(&self) -> (bool, bool) {
        let lease = self.held.guard();
        debug_assert!(
            lease.is_none_or(|held| held.pairs() == self.decode.is_some()),
            "a leased placement names a decode worker where it is a pair's, and nowhere else"
        );
        let leased = lease.is_some();
        let told = lease.is_some_and(|held| held.takes_end());
        // A tell takes an end as a stage does, and a pair's two sides share
        // the placement that tells, lease or none. Read where the document
        // takes no end: the sides of one that does are those already.
        #[cfg(feature = "follower")]
        if !told && self.encoders.owes_tell() {
            return (true, true);
        }
        (leased, told)
    }

    /// A pair's two sides, behind one call: what [`Self::sides`] answers of
    /// a placement that names a decode worker. The crate's own pair asks
    /// them here, where it has read that worker already.
    pub(super) fn pair_sides(mut self) -> (PlacementSide, Option<PlacementSide>) {
        let profile = self.profile;
        let (leased, told) = self.shared();
        let decode_profile = self.decode_profile.unwrap_or(profile);
        if !leased {
            // A pair of which nothing is owed shares nothing (no allocation,
            // no lock): each side keeps a placement of its own worker alone,
            // the decode worker moved from the pair's placement to its own.
            let decode = self.decode.take().map(|worker| PlacementSide {
                side: Side::Decode,
                recheck_in_flight: false,
                profile: decode_profile,
                kept: Kept::Own(Of::Whole(Self::alone(worker, decode_profile))),
            });
            let prefill = PlacementSide {
                side: Side::Prefill,
                recheck_in_flight: false,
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
            // Built where returned, as in `Self::sides`: a side holding one
            // shared pointer is still a placement's size, copied whole by a call.
            return (
                PlacementSide {
                    side: Side::Prefill,
                    recheck_in_flight: false,
                    profile,
                    kept: Kept::Own(Of::Shared(shared)),
                },
                Some(PlacementSide {
                    side: Side::Decode,
                    recheck_in_flight: false,
                    profile: decode_profile,
                    kept: Kept::Own(Of::Shared(pair)),
                }),
            );
        }
        let prefill = PlacementSide::told(Side::Prefill, profile, Of::Shared(shared));
        let decode = PlacementSide::told(Side::Decode, decode_profile, Of::Shared(pair));
        (prefill, Some(decode))
    }
}

impl PlacementSide {
    /// `side` of the placement `of`, shared with the handles on its end: a
    /// side under a document that takes an end.
    ///
    /// A side kept by itself is built where [`Placement::sides`] answers
    /// it, so that neither a placement nor a side is moved through here.
    fn told(side: Side, profile: &'static str, of: Of) -> Self {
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
            profile,
            kept: Kept::Told(handles),
        }
    }

    /// Marks this unlisted single side to rejudge its worker's live
    /// `sent.in_flight` members on drop whenever dropping this side does not
    /// itself trigger a lease or owed-send end (such as when a [`SideEnd`]
    /// handle outlives the guard, or on an unleased placement that sends no
    /// end).
    pub(super) fn recheck_in_flight_on_drop(&mut self) {
        self.recheck_in_flight = true;
    }

    /// The label of the profile that picked this side, as its placement
    /// names it: [`Placement::profile`], and for a pair's decode side
    /// [`Placement::decode_profile`]. For a pair the binding's canary
    /// decided, each is the canary's profile of the side. What a host
    /// counts the side under.
    #[must_use]
    pub fn profile(&self) -> &'static str {
        self.profile
    }

    /// A handle on this side's end, for whoever reads the side's answer
    /// ([`SideEnd::reported`]). A host asks one for each party that may
    /// learn how the side ended, or clones one. The side's end waits for
    /// every handle: it is said when the side and the last of them are
    /// gone.
    ///
    /// The handle is empty where the side keeps its placement by itself
    /// ([`Placement::sides`] says when): it allocates nothing and takes no
    /// lock.
    #[must_use]
    pub fn side_end(&self) -> SideEnd {
        match &self.kept {
            Kept::Own(_) => SideEnd(None),
            Kept::Told(told) => SideEnd(Some(Arc::clone(told))),
        }
    }

    /// For a single request placed by an in-process engine, returns its door
    /// and `(worker, dp_rank)` so extra load guards on the same `Placed` can
    /// notify `sent.in_flight` admission limits without duplicating the
    /// request's dispatch or booking transfer.
    pub(super) fn in_flight_target(
        &self,
    ) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        if self.side != Side::Single {
            return None;
        }
        match &self.kept {
            Kept::Own(of) => of.in_flight_target(),
            Kept::Told(told) => told.lock().of.in_flight_target(),
        }
    }

    /// [`Placement::in_flight_booking_key`], for an unsent single placement.
    pub(super) fn in_flight_booking_key(&self) -> Option<(&'static InProcess, booked::BookingKey)> {
        if self.side != Side::Single {
            return None;
        }
        match &self.kept {
            Kept::Own(of) => of.in_flight_booking_key(),
            Kept::Told(told) => told.lock().of.in_flight_booking_key(),
        }
    }

    /// This side of the request went out: its dispatch, said once
    /// ([`Placement::sent`]).
    pub fn sent(&mut self) {
        match &mut self.kept {
            Kept::Own(of) => of.sent(self.side),
            Kept::Told(told) => told.lock().of.sent(self.side),
        }
    }

    /// Whether the pair's decode stands chosen ([`Placement::decode_chosen`]),
    /// the same on either side of a pair; `false` on a single request's side
    /// and on a pair with no lease. Where it answers `false`,
    /// [`Self::decode_again`] is refused by name with no decision made, so
    /// the host sends the decode it holds without stating the request again.
    /// On a placement a controller's answer made, the call is the two halves
    /// (`decode_asked`, then `decode_placed`), and [`Self::decode_again`]
    /// refuses it by name where this answers `true`. A pair that shares its
    /// placement is read under the pair's lock, as that call is.
    #[must_use]
    pub fn decode_chosen(&self) -> bool {
        match &self.kept {
            Kept::Own(of) => of.decode_chosen(),
            Kept::Told(told) => told.lock().of.decode_chosen(),
        }
    }

    /// The pair's decode side decides its decode again behind the prefill's
    /// answer ([`Placement::decode_again`]), for a pair whose first decision
    /// booked its prefill alone, and answers the decode the request now goes
    /// to; its host sends it there and calls [`Self::sent`] at that send.
    /// What `request` lends the decision is asked under the pair's lock and
    /// must leave the pair's sides and their handles alone (the module's lock).
    ///
    /// Call it once the prefill side's send was said; the prefill side may
    /// be let go before or after. A prefill's end held for this side's word
    /// is said behind the decode the call took; behind a call that took no
    /// decode, it still waits.
    ///
    /// # Errors
    ///
    /// As [`Placement::decode_again`]: the placement stands as it stood
    /// before the call. A side that is not a pair's decode side, which is
    /// a pair's prefill side or a single request's one side, is refused
    /// with no decision made: [`Unplaced::Refused`] with
    /// [`DecisionRefused::Decode`] and [`DecodeRefused::NotChosen`].
    pub fn decode_again(
        &mut self,
        request: &PlaceRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Unplaced> {
        match &mut self.kept {
            Kept::Own(of) => of.decode_again(self.side, request),
            Kept::Told(told) => told.lock().of.decode_again(self.side, request),
        }
    }

    /// The routing key the side's decode call read
    /// ([`Self::decode_again`]), where the pair's first decision read
    /// another key or none ([`Placement::decode_again_keyed`]): taken once,
    /// by the answer that holds the decode's load guard
    /// ([`Placed::decode_again`](super::Placed::decode_again)), which
    /// counts the request under it from that call on. `None` behind any
    /// other call, and for a side that shares no pair's placement.
    pub(crate) fn decode_key(&self) -> Option<Box<str>> {
        match &self.kept {
            Kept::Own(of) => of.decode_key(),
            Kept::Told(told) => told.lock().of.decode_key(),
        }
    }

    /// Says the routing key the decode's load guard counts the request
    /// under, ahead of the side's decode call: the answer that holds that
    /// guard says it ([`Placed::decode_again`](super::Placed::decode_again)).
    /// The call's decision then reads its first decode without the request
    /// under that key, and under no other. `None` says a guard that counts
    /// under no key. A side that shares no pair's placement keeps nothing.
    ///
    /// A host that drives the placement itself says nothing here: its call
    /// goes by the key the pair's first decision read
    /// ([`PlaceRequest::counted_on_decode`]).
    pub(crate) fn counted_under(&self, key: Option<&str>) {
        match &self.kept {
            Kept::Own(of) => of.counted_under(key),
            Kept::Told(told) => told.lock().of.counted_under(key),
        }
    }
}

#[cfg(feature = "follower")]
impl PlacementSide {
    /// [`Placement::decode_asked`], the call of the pair's decode side:
    /// the first half of [`Self::decode_again`] for a host that runs under
    /// a controller. The call's turn is read and its frame made under the
    /// pair's lock, as [`Self::decode_again`] makes its request, and the
    /// future holds no lock. A side that is not a pair's decode side asks
    /// nothing, and its second half refuses it by name.
    pub fn decode_asked<'k, G: Generation>(
        &self,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = DecodeAsked<'k, G>> + Send + use<'k, G> {
        self.decode_asked_with_cancel(objects, request, wait, None)
    }

    /// Like [`Self::decode_asked`]. If this wait is dropped after queuing
    /// the frame, the callback receives the supplied start time.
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

    /// [`Placement::decode_placed`], the call of the pair's decode side:
    /// the second half. It answers the decode the request now goes to, as
    /// [`Self::decode_again`] does, and the order's words of that call
    /// hold across the two halves: a prefill's end that waited for this
    /// side's word is said behind the decode the call took. Behind a call
    /// that took no decode that end still waits for this side's word, for
    /// a side given up too: its send, which then says nothing of it. A
    /// prefill's end that comes behind that send is said when it comes.
    ///
    /// # Errors
    ///
    /// As [`Placement::decode_placed`], and as [`Self::decode_again`] for
    /// a side that is not a pair's decode side.
    pub fn decode_placed<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> Result<Arc<dyn Worker>, Unplaced> {
        self.decode_placed_with(asked, request, &mut None)
    }

    /// [`Self::decode_placed`], and beside its answer why the call gave a
    /// pick up, as [`Placement::decode_placed_saying`] says it. `None` also
    /// for a side that is not a pair's decode side.
    pub fn decode_placed_saying<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> (Result<Arc<dyn Worker>, Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = self.decode_placed_with(asked, request, &mut gave_up);
        (placed, gave_up)
    }

    /// The second half's one body ([`Self::decode_placed`]): the pair's
    /// lock, the placement's call under it, and the prefill's held end.
    /// `gave_up` is handed on to that call: nothing is written to it
    /// here.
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
            // The key the host's own engine read where the first decision
            // read another, kept for the decode's load guard as the
            // engine's own call keeps it.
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
    /// The side's end, with no outcome, of a side that keeps its placement
    /// by itself. A single request's placement says its own at its drop.
    /// A side that shares its placement with handles leaves the instant of
    /// this drop, and its end is said when the last of them is gone: here,
    /// where none is left.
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
                let mut pair = pair.lock();
                // The common drop of a side that ended: nothing is owed on
                // either side, so no word is said and no clock is read.
                if pair.placement.owes_events() {
                    let at = Instant::now();
                    pair.ended(self.side, End { at, outcome: None });
                }
            }
            Kept::Told(told) => {
                let target = {
                    let mut locked = told.lock();
                    let owes = locked.of.owes();
                    if owes {
                        locked.dropped = Some(Instant::now());
                    }
                    // When another handle (`SideEnd` / `RequestEnd`) still
                    // holds `told`, `Told::drop` does not run here; rejudge
                    // live `sent.in_flight` now behind `worker.decrement_load()`
                    // instead of waiting for that handle. Otherwise
                    // `Told::drop` runs immediately and `DecisionEngine::say`
                    // rejudges once with no extra work.
                    (self.recheck_in_flight && (!owes || Arc::strong_count(told) > 1))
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

/// A handle on one side's end ([`PlacementSide::side_end`]): whoever reads
/// the side's answer reports through it how the side ended.
///
/// Cheap to clone; it may go to another task and outlive the side. The
/// end is said once the side and every handle are gone. A handle dropped
/// with no report changes nothing. The default handle is empty, as is one
/// a side keeping its placement by itself hands out: a report through it
/// says nothing.
#[derive(Clone, Default)]
pub struct SideEnd(Option<Arc<Mutex<Told>>>);

impl SideEnd {
    /// Whether the handle is empty: a report through it reaches nobody.
    /// Its holder asks before it makes an outcome for the handle alone.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// The side ended with `outcome`, as this handle's holder read it
    /// ([`Outcome::reported`]); the clock is read here. The outcome is said
    /// once the side and every handle are gone, as [`Placement::ended`] says
    /// one, with the side, the serving worker and the span from the side's
    /// dispatch to this report (or to a later stated first-token read)
    /// written over the holder's. A send never said
    /// is said first; a pair's prefill reported so is held back as a sent
    /// one, so its chosen decode may still be sent or asked again. A later
    /// report writes an earlier one over, with its own instant.
    pub fn reported(&self, outcome: Outcome) {
        let Some(told) = &self.0 else {
            return;
        };
        let at = Instant::now();
        told.lock().reported = Some(End {
            at,
            outcome: Some(outcome),
        });
    }

    /// [`Self::reported`] for a side whose answer several readers tell. A
    /// failure reported before stands against `outcome` where its class is
    /// [`TransportClass::Ok`]: the side failed once one of its readers met
    /// a failure, whichever of them reports last. A failure is a report of
    /// any other class, and a later failure writes an earlier one over.
    pub fn reported_unless_failed(&self, outcome: Outcome) {
        let Some(told) = &self.0 else {
            return;
        };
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

    /// The answer this handle's holder read took `tokens_in` tokens of its
    /// request and gave `tokens_out`: what a host says through its own
    /// handle ([`RequestEnd::add_tokens`](super::RequestEnd::add_tokens)).
    /// Each call adds, saturating, so each reader of a side states its
    /// part. The outcome the side ends with carries the two sums. A side
    /// that ends with no outcome states none.
    pub(crate) fn add_tokens(&self, tokens_in: u32, tokens_out: u32) {
        let Some(told) = &self.0 else {
            return;
        };
        let mut told = told.lock();
        told.tokens_in = told.tokens_in.saturating_add(tokens_in);
        told.tokens_out = told.tokens_out.saturating_add(tokens_out);
    }

    /// `tokens_cached` of the request's tokens came from a cache, as this
    /// handle's holder read its answer: what a host says through its own
    /// handle
    /// ([`RequestEnd::add_cached_tokens`](super::RequestEnd::add_cached_tokens)).
    /// Each call adds, saturating, and the outcome the side ends with
    /// carries the sum. A side that ends with no outcome states none.
    pub(crate) fn add_cached_tokens(&self, tokens_cached: u32) {
        let Some(told) = &self.0 else {
            return;
        };
        let mut told = told.lock();
        told.tokens_cached = told.tokens_cached.saturating_add(tokens_cached);
    }

    /// The answer this handle's holder read gave its first token at
    /// `read_at`, to a dispatch at `dispatched_at`: what a host says through
    /// its own handle ([`RequestEnd::state_ttft`](super::RequestEnd::state_ttft)).
    /// The least time stated stands, at least one microsecond and saturating
    /// at `u32::MAX`. The side's reported outcome carries it, and an
    /// unreported side ends with a cancel that does. A zero span states none.
    pub(crate) fn state_ttft(&self, dispatched_at: Instant, read_at: Instant) {
        let Some(told) = &self.0 else {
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

/// A handle on one request's end, for whoever reads the request's answer:
/// the reader reports the answer's status through it ([`Self::report`]),
/// and may hold it past the request's load guard.
///
/// A route asks it of the guard ([`Self::of`]) and tests nothing of who
/// placed the request. The handle is empty for a guard that keeps no side
/// of the engine's. A classic guard keeps none. A guard made ahead of
/// its send keeps none until that send hands it the side: [`Placed::ahead`](crate::tracking::Placed::ahead)
/// until [`Placed::sent`](crate::tracking::Placed::sent), the load of a pair's prefill until
/// [`Unsent::sent`](crate::tracking::Unsent::sent). A guard made of another keeps none
/// ([`WorkerLoadGuard::replicate`]). A replica of a pair's prefill load is
/// the exception: it keeps the first load's handle
/// ([`Self::kept_by_replica_of`]). The handle is empty too where the
/// engine's document takes no end: none of its stages takes an outcome,
/// none of its admissions states a rate limit of tokens, and none states a
/// load limit beside a count of sends. An empty handle holds nothing, and a
/// report through it says nothing.
///
/// Where the handle is not empty, the engine hears the request's end once
/// the guard and every handle are gone. It hears the status last reported,
/// or the end as it heard it before where nobody reported (a client that
/// left). A failure reported stands against a good answer reported behind
/// it: a side several readers tell failed once one of them met a failure.
#[derive(Clone, Debug, Default)]
pub struct RequestEnd(SideEnd);

impl RequestEnd {
    /// The handle on the end of the request `guard` counts. A classic
    /// guard pays one test of the word it keeps nothing in: the word is
    /// compared where it lies, and read only for a guard that keeps
    /// something.
    #[inline]
    pub fn of(guard: &WorkerLoadGuard) -> Self {
        if guard.kept().is_none() {
            return Self::default();
        }
        Self(kept_side_end(guard))
    }

    /// The request ended with `status`, as the reader of its answer took
    /// it. `answered` says whether the worker itself answered the request:
    /// at a route's account, whether the answer carries the worker's mark
    /// (the route's own record of an upstream answer) or is the route's
    /// refusal of a body the worker gave over the limit.
    ///
    /// The end's class is the crate's one mapping of an HTTP status: under
    /// 400 a success, 408 and 504 a timeout, any other 4xx the client's
    /// error, and a 5xx the server's error where the worker answered the
    /// request, a failed connection where it did not.
    ///
    /// The outcome is made behind the handle's test: an empty handle pays
    /// that test, and nothing is asked or classed for it.
    #[inline]
    pub fn report(&self, status: u16, answered: impl FnOnce() -> bool) {
        if !self.0.is_empty() {
            reported(&self.0, status, answered());
        }
    }

    /// [`Self::report`] for a reader that works its status out of what it
    /// read: `read` is asked only behind the handle's test, and answers the
    /// status and whether the worker itself answered the request. `None`
    /// reports nothing: an end that says nothing about its worker.
    #[inline]
    pub fn report_with(&self, read: impl FnOnce() -> Option<(u16, bool)>) {
        if !self.0.is_empty() {
            if let Some((status, answered)) = read() {
                reported(&self.0, status, answered);
            }
        }
    }

    /// The answer this handle's holder read took `tokens_in` tokens of its
    /// request and gave `tokens_out`: the two counts of the outcome the
    /// engine hears ([`Outcome::tokens_in`], [`Outcome::tokens_out`]). The
    /// reader of an answer states them once, ahead of its end's report.
    /// Each call adds, saturating, so the readers of a request's several
    /// answers each state their own. An end with no outcome reported
    /// states none: a client that left.
    ///
    /// A pair states its counts on its decode's end alone. A prompt counted
    /// on both ends would be taken twice by whoever sums a request's use.
    ///
    /// An empty handle pays its one test, and nothing is added for it.
    #[inline]
    pub fn add_tokens(&self, tokens_in: u32, tokens_out: u32) {
        self.0.add_tokens(tokens_in, tokens_out);
    }

    /// `tokens_cached` of the request's tokens came from a cache: the third
    /// count of the outcome the engine hears ([`Outcome::tokens_cached`]).
    /// It is a part of the tokens [`Self::add_tokens`] states as the
    /// request's, never a number beside them. The reader of an answer
    /// states it once, ahead of its end's report, where the answer states
    /// one. Each call adds, saturating. A reader whose answer states none
    /// makes no call: the request's tokens then count as uncached, whole.
    ///
    /// A pair states it on its decode's end alone, as it states the two.
    ///
    /// An empty handle pays its one test, and nothing is added for it.
    #[inline]
    pub fn add_cached_tokens(&self, tokens_cached: u32) {
        self.0.add_cached_tokens(tokens_cached);
    }

    /// The answer this handle's holder read gave its first output token at
    /// `read_at`, to a dispatch at `dispatched_at`: the time to a first token
    /// of the outcome the engine hears ([`Outcome::ttft_micros`]). A host
    /// that streams states it ahead of its end's report. `dispatched_at` is
    /// no earlier than the side's send, which is where the outcome's span
    /// runs from. The least time stated stands, at least one microsecond and
    /// saturating at `u32::MAX`. A zero span states none; an end carrying a
    /// stated time falls no earlier than `read_at`.
    /// An end with no outcome reported, a client that left, is a cancel
    /// that carries it and none of the stated tokens.
    ///
    /// An empty handle pays its one test, and nothing is stated for it.
    #[inline]
    pub fn state_ttft(&self, dispatched_at: Instant, read_at: Instant) {
        self.0.state_ttft(dispatched_at, read_at);
    }

    /// Whether the handle is empty. A reader that would hold something for
    /// its report alone asks first, and holds nothing for an empty handle.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// A replica of `guard` that keeps the handle on `guard`'s end: asked
    /// for its own handle, the replica then answers the same side
    /// ([`Self::of`]). A fan-out's and a batch's prefill loads are such
    /// replicas, and each child tells the one prefill side through its own.
    /// A guard whose kept value is no side of the engine's leaves its
    /// replica with nothing kept. Out of line: a guard that keeps nothing
    /// is replicated where its load stands, and never comes here.
    #[inline(never)]
    pub fn kept_by_replica_of(guard: &WorkerLoadGuard) -> WorkerLoadGuard {
        let end = Self::of(guard);
        let replica = guard.replicate();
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

/// One request's end as several readers of its answers tell it: the streams
/// of a batch, which is one placement. The first failure one of them meets
/// takes the handle, told or not, so it stands against whatever a sibling
/// meets behind it. A good end takes the handle for the last reader alone:
/// the request ended well once every reader's stream did, and a stream
/// dropped unread leaves the request untold, as a client that left does.
pub struct SharedEnd(Mutex<SharedState>);

impl SharedEnd {
    /// `end` for the readers of one request's answers. Each reader takes
    /// its share by [`Self::reader`].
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

    /// One reader's part of the request's tokens, stated ahead of its own
    /// end ([`RequestEnd::add_tokens`]): added through the handle the
    /// readers still share. A part stated behind the handle's taking is
    /// dropped: a reader's failure took the request's end with it.
    pub fn add_tokens(&self, tokens_in: u32, tokens_out: u32) {
        self.0.lock().end.add_tokens(tokens_in, tokens_out);
    }

    /// One reader's part of the request's cached tokens, stated ahead of
    /// its own end ([`RequestEnd::add_cached_tokens`]) as its part of the
    /// two counts is ([`Self::add_tokens`]). A part stated behind the
    /// handle's taking is dropped.
    pub fn add_cached_tokens(&self, tokens_cached: u32) {
        self.0.lock().end.add_cached_tokens(tokens_cached);
    }

    /// One reader's time to the request's first token, stated ahead of its
    /// own end ([`RequestEnd::state_ttft`]): `dispatched_at` is no earlier
    /// than the side's send, and the least time its readers state stands
    /// while any reader stays open, even behind a sibling's failure taking
    /// the handle. Once every reader has ended, a later time is dropped.
    pub fn state_ttft(&self, dispatched_at: Instant, read_at: Instant) {
        self.0.lock().ttft.state_ttft(dispatched_at, read_at);
    }

    /// The handle for a reader that met its end, `failed` or good: the
    /// request's own for the first failure, told or not, and for the last
    /// good end, the empty one for any other. A first failure the host
    /// takes no sample of tells nothing, and a sibling's failure
    /// behind it is not told either: the request failed, whichever failure
    /// its client is handed.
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

/// Primary guard payload for a listed preemptible single request under
/// `sent.in_flight`: notifies `GuardHold::before_release` before the worker's
/// load decrements, then drops the placement side before the guard hold.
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

/// [`RequestEnd::of`] for a guard that keeps something, out of line: a
/// classic guard never comes here. It takes the guard and reads the kept
/// value itself, so the caller's test loads nothing.
#[inline(never)]
fn kept_side_end(guard: &WorkerLoadGuard) -> SideEnd {
    if let Some(side) = guard.kept_ref::<PlacementSide>() {
        return side.side_end();
    }
    if let Some(guarded) = guard.kept_ref::<GuardedSide>() {
        return guarded.side_end();
    }
    // A replica keeps the handle of the guard it was made of
    // ([`RequestEnd::kept_by_replica_of`]): the same side.
    guard
        .kept_ref::<RequestEnd>()
        .map_or_else(SideEnd::default, |end| end.0.clone())
}

/// [`RequestEnd::report`] through a handle a stage hears, out of line. No
/// good answer is written over a failure told on the same side.
#[inline(never)]
pub(super) fn reported(end: &SideEnd, status: u16, answered: bool) {
    end.reported_unless_failed(Outcome::reported(status, transport_class(status, answered)));
}

/// The class of an end of `status`, the one mapping of a host's routes: a
/// status under 400 is a success, 408 and 504 a timeout, any other 4xx the
/// client's error. A 5xx follows whether the worker answered the request.
/// Where it did, the 5xx is the server's error, whoever wrote the status:
/// the worker's own, the 502 a route makes of an answer it cannot map,
/// or the 502 a route makes of a worker's body over its limit, which
/// carries no mark and is known by its code. Where no answer of the
/// worker stands, the 5xx is the host's own, so it reads as a failed
/// connection.
///
/// A route over gRPC reads the word off the status itself: a status the
/// transport made, or one of the worker's side ending the call, is no
/// answer of the worker's.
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
