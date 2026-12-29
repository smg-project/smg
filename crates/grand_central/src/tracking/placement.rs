//! One placed request as its host keeps it, from the engine's answer to the request's end.

use std::{cell::Cell, fmt, num::NonZeroU16, sync::Arc, time::Instant};
#[cfg(feature = "follower")]
use std::{future::Future, time::Duration};

use smg_worker::identity::basic::{Worker, WorkerLoadGuard};
#[cfg(feature = "follower")]
use smg_worker::registry::Generation;

use super::{
    ahead_guard::AheadGuard,
    decision_guard::{micros, DecisionGuard},
    lease::{Outcome, Side},
    rank_credit::{RankSend, SendSize},
};
#[cfg(feature = "follower")]
use crate::service::client::{DeferredClose, SessionGone};
use crate::{
    engine::{
        decision::Share,
        decision_engine::{DecideOutcome, DecisionRefused, DecodeRefused},
        framework::admission::booked,
        in_process::{InFlightDrop, InProcess, Loaded},
        records::{stated_rank, worker_id},
        view::{Session, WorkerId},
        Overlap, PlaceRequest, Unplaced,
    },
    store::GatewayId,
};
#[cfg(feature = "follower")]
use crate::{
    engine::{
        decision::CONTROLLER, framework::admission::put_out::Mark, DecodeAsked, GivenUp,
        WithoutController,
    },
    service::client::Link,
    worker_host::Objects,
};

mod key_read;
#[cfg(feature = "follower")]
mod tell;

pub use key_read::KeyRead;
pub(crate) use key_read::{KeyReads, Told};
#[cfg(feature = "follower")]
use tell::Tell;

#[cfg(feature = "follower")]
pub(crate) type DecodeParts<'p> = (
    &'p Arc<dyn Worker>,
    &'p mut Option<Arc<dyn Worker>>,
    Option<&'p mut DecisionGuard<&'static InProcess>>,
);

/// The encoders of an encode request's items, as the host's own worker objects.
#[derive(Debug, Default)]
pub struct Encoders(Option<Box<Named>>);

#[derive(Debug)]
struct Named {
    workers: Box<[Arc<dyn Worker>]>,
    one: bool,
    overload_lifted: bool,
    send: Option<Owed>,
    #[cfg(feature = "follower")]
    host_placed: Option<Box<HostPlaced>>,
}

thread_local! {
    static ROOM: Cell<Option<Box<Named>>> = const { Cell::new(None) };
}

#[inline]
fn take_room() -> Box<Named> {
    if let Ok(Some(named)) = ROOM.try_with(Cell::take) {
        debug_assert!(named.vacant());
        return named;
    }
    take_room_slow()
}

#[cold]
#[inline(never)]
fn take_room_slow() -> Box<Named> {
    Encoders::room(Box::default(), false, false, None)
}

impl Named {
    #[inline]
    fn prepare_for_reuse(&mut self) -> bool {
        let Self {
            workers,
            one,
            overload_lifted,
            send,
            #[cfg(feature = "follower")]
            host_placed,
        } = self;
        #[cfg(feature = "follower")]
        if host_placed.is_some() {
            return false;
        }
        if !workers.is_empty() {
            return false;
        }
        *one = false;
        *overload_lifted = false;
        *send = None;
        true
    }

    #[inline]
    fn vacant(&self) -> bool {
        let Self {
            workers,
            one,
            overload_lifted,
            send,
            #[cfg(feature = "follower")]
            host_placed,
        } = self;
        #[cfg(feature = "follower")]
        if host_placed.is_some() {
            return false;
        }
        workers.is_empty() && !*one && !*overload_lifted && send.is_none()
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Unleased {
    pub(crate) size: SendSize,
    pub(crate) issued_micros: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Owes {
    Send,
    End,
    Nothing,
}

pub(super) struct SendOwed {
    door: &'static InProcess,
    worker: WorkerId,
    dp_rank: u16,
    size: SendSize,
    issued_micros: u64,
    decided: Instant,
    owes: Owes,
    share: Share,
    /// Zero before the send, after its end, and where the counting document ends no send.
    ends: u32,
}

impl fmt::Debug for SendOwed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut send = f.debug_struct("SendOwed");
        send.field("worker", &self.worker)
            .field("dp_rank", &self.dp_rank)
            .field("owes", &self.owes);
        send.finish_non_exhaustive()
    }
}

impl SendOwed {
    #[inline]
    pub(super) fn door(&self) -> &'static InProcess {
        self.door
    }

    #[inline]
    pub(super) fn target(&self) -> (WorkerId, u16) {
        (self.worker, self.dp_rank)
    }

    #[inline]
    fn rank_send(&self, at_micros: u64) -> RankSend {
        RankSend {
            rank: (self.worker, self.dp_rank),
            at_micros,
            size: self.size,
            share: self.share,
        }
    }

    #[inline]
    pub(super) fn sent_at(&self, now: Instant) -> RankSend {
        let since = micros(now.saturating_duration_since(self.decided));
        self.rank_send(self.issued_micros + u64::from(since))
    }

    #[inline]
    pub(super) fn end_record(&self) -> RankSend {
        self.rank_send(self.issued_micros)
    }

    fn sent(&mut self, now: Instant) {
        if self.owes != Owes::Send {
            return;
        }
        self.owes = Owes::End;
        let sent = self.sent_at(now);
        let door = self.door;
        let _ = door.sent(|ends| {
            self.ends = ends;
            sent
        });
    }

    /// A send never said is said first, at the end's instant: a request whose send failed was sent.
    fn ended(&mut self, at: impl FnOnce() -> Instant) {
        if self.owes == Owes::Send {
            self.sent(at());
        }
        self.owes = Owes::Nothing;
        self.let_go();
    }

    #[inline]
    fn let_go(&mut self) {
        if self.ends != 0 {
            self.end_said();
        }
    }

    #[inline(never)]
    fn end_said(&mut self) {
        let ends = std::mem::take(&mut self.ends);
        self.door.sent_ended(self.end_record(), ends);
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Followed {
    pub(crate) key: Session,
    pub(crate) worker: WorkerId,
    pub(crate) at_micros: u64,
}

/// The table reads the send's word as it stands at the send: where a claim took the pin's place
/// since the follow, the worker joins the key's pins again.
struct PinOwed {
    door: &'static InProcess,
    stated: Followed,
    owes: Owes,
}

impl fmt::Debug for PinOwed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut send = f.debug_struct("PinOwed");
        send.field("stated", &self.stated).field("owes", &self.owes);
        send.finish_non_exhaustive()
    }
}

impl PinOwed {
    #[inline(never)]
    fn sent(&mut self) {
        if self.owes != Owes::Send {
            return;
        }
        self.owes = Owes::End;
        self.door.pin_sent(self.stated);
    }

    #[inline(never)]
    fn ended(&mut self) {
        self.sent();
        self.owes = Owes::Nothing;
    }
}

#[derive(Clone, Copy)]
pub(super) struct DropTarget(pub(super) &'static InProcess, pub(super) (WorkerId, u16));

impl fmt::Debug for DropTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("DropTarget").field(&self.1).finish()
    }
}

#[derive(Debug)]
enum Owed {
    Counts(SendOwed),
    Table(PinOwed),
    DropOnly(DropTarget),
}

impl Encoders {
    #[cfg(feature = "follower")]
    #[must_use]
    pub(crate) fn named(workers: Vec<Arc<dyn Worker>>, one: bool, overload_lifted: bool) -> Self {
        Self(Some(Self::room(
            workers.into_boxed_slice(),
            one,
            overload_lifted,
            None,
        )))
    }

    pub(crate) fn set_workers(
        &mut self,
        workers: Vec<Arc<dyn Worker>>,
        one: bool,
        overload_lifted: bool,
    ) {
        let named = self
            .0
            .get_or_insert_with(|| Self::room(Box::default(), false, false, None));
        named.workers = workers.into_boxed_slice();
        named.one = one;
        named.overload_lifted = overload_lifted;
    }

    #[cold]
    #[inline(never)]
    fn in_flight_drop(door: &'static InProcess, rank: (WorkerId, u16)) -> Self {
        let mut named = take_room();
        named.send = Some(Owed::DropOnly(DropTarget(door, rank)));
        Self(Some(named))
    }

    fn room(
        workers: Box<[Arc<dyn Worker>]>,
        one: bool,
        overload_lifted: bool,
        send: Option<Owed>,
    ) -> Box<Named> {
        Box::new(Named {
            workers,
            one,
            overload_lifted,
            send,
            #[cfg(feature = "follower")]
            host_placed: None,
        })
    }

    #[cfg(feature = "follower")]
    fn host_placed(&mut self) -> &mut HostPlaced {
        let named = self
            .0
            .get_or_insert_with(|| Self::room(Box::default(), false, false, None));
        named.host_placed.get_or_insert_with(Box::default)
    }

    #[inline]
    pub(crate) fn owing(
        door: &'static InProcess,
        rank: (WorkerId, u16),
        stated: Unleased,
        decided: Instant,
    ) -> Self {
        let mut named = take_room();
        named.send = Some(Owed::Counts(SendOwed {
            door,
            worker: rank.0,
            dp_rank: rank.1,
            size: stated.size,
            issued_micros: stated.issued_micros,
            decided,
            owes: Owes::Send,
            share: Share::default(),
            ends: 0,
        }));
        Self(Some(named))
    }

    #[inline]
    #[must_use]
    pub(crate) fn stating(mut self, share: Share) -> Self {
        if let Some(Owed::Counts(send)) = self.send() {
            send.share = share;
        }
        self
    }

    #[inline]
    pub(super) fn from_send(send: SendOwed) -> Self {
        Self(Some(Self::room(
            Box::default(),
            false,
            false,
            Some(Owed::Counts(send)),
        )))
    }

    #[inline]
    pub(super) fn take_unsent_send(&mut self) -> Option<SendOwed> {
        let named = self.0.as_deref()?;
        #[cfg(feature = "follower")]
        if named.host_placed.is_some() {
            return None;
        }
        if !named.workers.is_empty()
            || !matches!(
                named.send,
                Some(Owed::Counts(ref s)) if s.owes == Owes::Send && !s.door.reads_in_flight()
            )
        {
            return None;
        }
        let mut named = self.0.take()?;
        let send = match named.send.take() {
            Some(Owed::Counts(send)) => send,
            _ => return None,
        };
        named.one = false;
        named.overload_lifted = false;
        let _ = ROOM.try_with(|slot| slot.replace(Some(named)));
        Some(send)
    }

    #[inline]
    pub(crate) fn following(door: &'static InProcess, stated: Followed) -> Self {
        let mut named = take_room();
        named.send = Some(Owed::Table(PinOwed {
            door,
            stated,
            owes: Owes::Send,
        }));
        Self(Some(named))
    }

    #[cfg(feature = "follower")]
    #[inline]
    fn rides(&self) -> bool {
        let rides = |named: &Named| named.send.is_some() || named.tell().is_some();
        self.0.as_deref().is_some_and(rides)
    }

    #[inline]
    fn send(&mut self) -> Option<&mut Owed> {
        self.0.as_deref_mut()?.send.as_mut()
    }

    #[inline(never)]
    fn send_said(&mut self, side: Side) {
        let Some(named) = self.0.as_deref_mut().filter(|_| side != Side::Encode) else {
            return;
        };
        if let Some(Owed::Counts(send)) = named.send.as_mut() {
            send.sent(Instant::now());
        } else if let Some(Owed::Table(pin)) = named.send.as_mut() {
            pin.sent();
        }
    }

    #[inline(never)]
    fn riders_end(&mut self, side: Side, told: Option<&Outcome>, at: impl FnOnce() -> Instant) {
        let Some(named) = self.0.as_deref_mut() else {
            return;
        };
        #[cfg(feature = "follower")]
        if let Some(tell) = named.tell_mut() {
            tell.ended(side, told);
        }
        #[cfg(not(feature = "follower"))]
        let _ = told;
        if side == Side::Encode {
            return;
        }
        if let Some(Owed::Counts(send)) = named.send.as_mut() {
            send.ended(at);
        } else if let Some(Owed::Table(pin)) = named.send.as_mut() {
            pin.ended();
        }
    }

    #[inline]
    fn owes(&self) -> bool {
        self.0.as_deref().is_some_and(|named| {
            let send = named.send.as_ref();
            let owes = if let Some(Owed::Counts(send)) = send {
                send.owes != Owes::Nothing
            } else if let Some(Owed::Table(pin)) = send {
                pin.owes != Owes::Nothing
            } else {
                false
            };
            #[cfg(feature = "follower")]
            let owes = owes || named.tell().is_some_and(Tell::owes);
            owes
        })
    }

    #[inline]
    fn owes_send(&self) -> bool {
        self.0
            .as_deref()
            .is_some_and(|named| match named.send.as_ref() {
                Some(Owed::Counts(send)) => send.owes == Owes::Send,
                Some(Owed::Table(pin)) => pin.owes == Owes::Send,
                Some(Owed::DropOnly(_)) => false,
                None => false,
            })
    }

    fn sends_end(&self) -> bool {
        matches!(
            self.0.as_deref().and_then(|named| named.send.as_ref()),
            Some(Owed::Counts(send)) if send.ends != 0
        )
    }

    fn in_flight_target(
        &self,
        worker: &dyn Worker,
    ) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        match self.0.as_deref()?.send.as_ref()? {
            Owed::Counts(send) => Some((send.door, (send.worker, send.dp_rank), None)),
            Owed::Table(pin) => Some((
                pin.door,
                (pin.stated.worker, stated_rank(&worker.metadata().spec)),
                None,
            )),
            Owed::DropOnly(target) => Some((target.0, target.1, None)),
        }
    }

    fn sends_to(&self) -> Option<WorkerId> {
        let send = self.0.as_deref()?.send.as_ref();
        if let Some(Owed::Counts(send)) = send {
            Some(send.worker)
        } else if let Some(Owed::Table(pin)) = send {
            Some(pin.stated.worker)
        } else {
            None
        }
    }

    #[cfg(feature = "follower")]
    #[inline]
    fn tell(&mut self) -> Option<&mut Tell> {
        self.0.as_deref_mut()?.tell_mut()
    }

    #[cfg(feature = "follower")]
    #[inline]
    pub(super) fn owes_tell(&self) -> bool {
        let tell = self.0.as_deref().and_then(Named::tell);
        tell.is_some_and(Tell::owes)
    }

    /// The placed items' encoders in the items' order: one per item, one per chunk of items, or one
    /// for all where the items were placed as one; empty where nothing was placed.
    #[must_use]
    pub fn workers(&self) -> &[Arc<dyn Worker>] {
        self.0.as_deref().map_or(&[], |named| &named.workers)
    }

    /// Whether the items were placed as one, on the one encoder
    /// ([`EncodePlaced::one`](crate::engine::EncodePlaced::one)).
    #[must_use]
    pub fn one(&self) -> bool {
        self.0.as_deref().is_some_and(|named| named.one)
    }

    /// Whether this decision lifted the overload veto to pick the encoders: false where the
    /// caller's constraints had already lifted it
    /// ([`EncodePlaced::overload_lifted`](crate::engine::EncodePlaced::overload_lifted)).
    #[must_use]
    pub fn overload_lifted(&self) -> bool {
        self.0.as_deref().is_some_and(|named| named.overload_lifted)
    }
}

impl Drop for Encoders {
    #[inline]
    fn drop(&mut self) {
        if let Some(named) = self.0.take() {
            release(named);
        }
    }
}

#[inline(never)]
fn release(mut named: Box<Named>) {
    if let Some(Owed::Counts(send)) = named.send.as_mut() {
        send.let_go();
    }
    if named.prepare_for_reuse() {
        let _ = ROOM.try_with(|slot| slot.replace(Some(named)));
    }
}

#[derive(Debug)]
pub(super) struct Held(Option<Box<DecisionGuard<&'static InProcess>>>);

impl Held {
    #[inline]
    pub(super) fn guard(&self) -> Option<&DecisionGuard<&'static InProcess>> {
        self.0.as_deref()
    }

    #[inline]
    pub(super) fn guard_mut(&mut self) -> Option<&mut DecisionGuard<&'static InProcess>> {
        self.0.as_deref_mut()
    }
}

impl Drop for Held {
    #[inline]
    fn drop(&mut self) {
        if let Some(guard) = self.0.take() {
            let_go(guard);
        }
    }
}

#[inline(never)]
fn let_go(guard: Box<DecisionGuard<&'static InProcess>>) {
    drop(guard);
}

#[cfg(feature = "follower")]
#[derive(Debug, Default)]
struct HostPlaced {
    count: Option<WithoutController>,
    tell: Option<Tell>,
}

#[cfg(feature = "follower")]
impl Named {
    fn tell(&self) -> Option<&Tell> {
        self.host_placed.as_deref()?.tell.as_ref()
    }

    fn tell_mut(&mut self) -> Option<&mut Tell> {
        self.host_placed.as_deref_mut()?.tell.as_mut()
    }
}

/// One placed request, kept by its host until the request ends.
#[derive(Debug)]
pub struct Placement<'a> {
    pub worker: Arc<dyn Worker>,
    /// Its host leaves it in place: [`Placement::decode_id`] answers `None` once it is taken out.
    pub decode: Option<Arc<dyn Worker>>,
    /// Its host leaves this value in place: it also carries the controller's tell and count and the
    /// send owed under no lease, and taking it out drops them uncounted and untold.
    pub encoders: Encoders,
    pub routing_key: Option<&'a str>,
    /// Custom names beyond 1,024 per process or longer than 256 bytes collapse to `other`, sharing
    /// that label with a profile named `other`.
    pub profile: &'static str,
    pub decode_profile: Option<&'static str>,
    pub overlap: Overlap,
    /// A pair keeps the number even for its binding's own profile, since a spec put in force
    /// between its two decisions may write another profile on that binding.
    pub(crate) named: Option<NonZeroU16>,
    pub(super) held: Held,
}

impl Placement<'_> {
    #[must_use]
    pub(crate) fn alone(worker: Arc<dyn Worker>, profile: &'static str) -> Self {
        Self {
            worker,
            decode: None,
            encoders: Encoders::default(),
            routing_key: None,
            profile,
            decode_profile: None,
            overlap: Overlap::NONE,
            named: None,
            held: Held(None),
        }
    }

    #[must_use]
    // Always inline: under a plain `#[inline]` the compiler keeps a call, which every request a
    // whole decision places would pay.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "a whole decision as its call holds it, the target's workers and what the placement owes under no lease"
    )]
    pub(crate) fn taken(
        engine: Loaded<'static, '_>,
        decided: &DecideOutcome,
        later: bool,
        now: Instant,
        index: usize,
        worker: Arc<dyn Worker>,
        decode: Option<Arc<dyn Worker>>,
        owes: impl FnOnce((WorkerId, u16)) -> Encoders,
        states: impl FnOnce(&mut DecisionGuard<&'static InProcess>),
    ) -> Option<Self> {
        let pick = decided.decision.pick();
        // Read here: the trace's number is a position in the document that decided.
        let profile = pick.map(|pick| engine.told_at(pick.trace.profile));
        let target = pick.and_then(|pick| pick.targets.as_slice().get(index).copied());
        // A pick states its overlap of its first target's worker alone: a target with the first's
        // id (a pair's targets share their prefill) is stated it, any other none.
        let first = pick.and_then(|pick| pick.targets.first());
        let overlap = match (pick, first, target) {
            (Some(pick), Some(first), Some(target)) if target.id == first.id => pick.overlap(),
            _ => Overlap::NONE,
        };
        // Held before every refusal below, so a lease ends at this guard's drop where no placement
        // is made.
        let leased = decided.lease.is_some();
        let mut held = Held(if leased {
            let (door, gateway) = (engine.object, GatewayId::LOCAL);
            let room = Box::new_uninit();
            let guard = DecisionGuard::holding(door, gateway, decided.copied(), later, now);
            Some(Box::write(room, guard))
        } else {
            None
        });
        let ((profile, told), target) = (profile?, target?);
        let encoders = match held.guard_mut() {
            Some(held) => {
                // Stated in the call that decided: a lease's word goes to the stages that stood at
                // its issue, whatever document is in force when the placement is split.
                held.take_as_told(told, index)?;
                states(held);
                Encoders::default()
            }
            None => {
                let share = pick.map_or_else(Share::default, |pick| pick.share_at(index));
                let mut encoders = owes((target.id, target.dp_rank)).stating(share);
                if decode.is_some()
                    && encoders.0.is_none()
                    && super::placed::is_unobservable(worker.as_ref())
                {
                    encoders = Encoders::in_flight_drop(engine.object, (target.id, target.dp_rank));
                }
                encoders
            }
        };
        debug_assert_eq!(
            (worker_id(worker.as_ref()), decode.as_deref().map(worker_id)),
            (target.id, target.pair.map(|pair| pair.decode_id)),
            "the workers stand at the target's positions"
        );
        Some(Self {
            worker,
            decode,
            encoders,
            routing_key: None,
            profile,
            decode_profile: None,
            overlap,
            named: None,
            held,
        })
    }

    #[cfg(feature = "follower")]
    #[must_use]
    pub(crate) fn linked(
        held: Box<DecisionGuard<&'static InProcess>>,
        index: usize,
        worker: Arc<dyn Worker>,
        decode: Option<Arc<dyn Worker>>,
    ) -> Option<Self> {
        let mut held = Held(held.lease().is_some().then_some(held));
        if let Some(held) = held.guard_mut() {
            held.take_as_told(Told::of(true, false), index)?;
        }
        Some(Self {
            worker,
            decode_profile: decode.is_some().then_some(CONTROLLER),
            decode,
            encoders: Encoders::default(),
            routing_key: None,
            profile: CONTROLLER,
            overlap: Overlap::NONE,
            named: None,
            held,
        })
    }

    pub(crate) fn keep_held_tokens(&mut self, tokens: u32) {
        if let Some(held) = self.held.guard_mut() {
            held.keep_held_tokens(tokens);
        }
    }

    #[inline]
    pub(crate) fn lease_mut(&mut self) -> Option<&mut DecisionGuard<&'static InProcess>> {
        self.held.guard_mut()
    }

    #[cfg(feature = "follower")]
    pub(crate) fn encode_out(&mut self, now: Instant) {
        if let Some(held) = self.held.guard_mut() {
            held.encode_out(now);
        }
    }

    #[cfg(feature = "follower")]
    pub(crate) fn tells(
        &mut self,
        link: &Link,
        engine: &'static InProcess,
        rows: [Option<WorkerId>; 2],
    ) {
        let own = self.held.guard().and_then(DecisionGuard::lease);
        let lease = own.map_or_else(|| engine.own_id(), |own| own.lease.id);
        let tell = Tell::new(link, lease, rows, self.decode.is_some());
        self.encoders.host_placed().tell = Some(tell);
    }

    #[cfg(feature = "follower")]
    pub(crate) fn tells_decode(&mut self, row: impl FnOnce() -> Option<WorkerId>) {
        if let Some(tell) = self.encoders.tell() {
            tell.names_decode(row());
        }
    }

    #[cfg(feature = "follower")]
    #[inline]
    pub(super) fn tell(&mut self, side: Side, outcome: Option<&Outcome>) {
        if let Some(tell) = self.encoders.tell() {
            tell.ended(side, outcome);
        }
    }

    /// The kind of source each side's sessions rule read its routing key from as an override: the
    /// single side or a pair's prefill first, then a pair's decode.
    #[must_use]
    #[inline]
    pub fn key_read(&self) -> [KeyRead; 2] {
        match self.held.guard() {
            Some(held) => held.was_told().key_read(held.decision()),
            None => [KeyRead::NONE; 2],
        }
    }

    /// The placement without the routing key it borrowed of its request; its host reads the key
    /// first.
    #[must_use]
    pub fn kept(self) -> Placement<'static> {
        Placement {
            worker: self.worker,
            decode: self.decode,
            encoders: self.encoders,
            routing_key: None,
            profile: self.profile,
            decode_profile: self.decode_profile,
            overlap: self.overlap,
            named: self.named,
            held: self.held,
        }
    }

    /// The count owed where the host's own engine placed the request in its controller's stead
    /// ([`WithoutController`]); an answer made of this placement makes it once, at the send.
    #[cfg(feature = "follower")]
    #[must_use]
    #[inline]
    pub fn without_controller(&self) -> Option<WithoutController> {
        self.encoders.0.as_deref()?.host_placed.as_deref()?.count
    }

    #[cfg(feature = "follower")]
    pub(crate) fn owes_count(&mut self, count: WithoutController) {
        self.encoders.host_placed().count = Some(count);
    }

    /// The id of the worker the request goes to, for the workers a next attempt states as tried:
    /// the host's own id of it.
    #[must_use]
    pub fn id(&self) -> WorkerId {
        match self.held.guard() {
            #[cfg(feature = "follower")]
            Some(held) if held.door().is_none() => worker_id(self.worker.as_ref()),
            Some(held) => held.target().id,
            None => {
                let sends_to = self.encoders.sends_to();
                sends_to.unwrap_or_else(|| worker_id(self.worker.as_ref()))
            }
        }
    }

    pub(super) fn reads_in_flight(&self) -> bool {
        self.in_flight_target()
            .is_some_and(|(door, ..)| door.reads_in_flight())
    }

    pub(super) fn in_flight_target(
        &self,
    ) -> Option<(&'static InProcess, (WorkerId, u16), Option<u64>)> {
        if let Some(held) = self.held.guard() {
            let (door, target, lease) = held.in_flight_target()?;
            return Some((*door, target, lease));
        }
        self.encoders.in_flight_target(self.worker.as_ref())
    }

    pub(super) fn in_flight_unreported_target(
        &self,
    ) -> Option<(&'static InProcess, (WorkerId, u16))> {
        if self.decode.is_some()
            || self.held.guard().is_some_and(DecisionGuard::owes)
            || self.encoders.sends_end()
        {
            return None;
        }
        let (door, target, _) = self.in_flight_target()?;
        Some((door, target))
    }

    /// For a booked in-process placement, returns the engine door and
    /// admission booking key so [`Placed::ahead`](crate::tracking::Placed::ahead)
    /// can pair its primary guard with the standing booking before dispatch.
    pub(super) fn in_flight_booking_key(&self) -> Option<(&'static InProcess, booked::Key)> {
        let held = self.held.guard()?;
        let door = *held.door()?;
        let leased = held.lease()?;
        let key = booked::booked(held.decision(), &leased.lease)?;
        Some((door, key))
    }

    /// The id of a pair's decode worker, as [`Self::id`] answers the prefill's; `None` where the
    /// placement holds no decode worker.
    #[must_use]
    pub fn decode_id(&self) -> Option<WorkerId> {
        let decode = self.decode.as_deref()?;
        let held = self.held.guard();
        // A controller's target names its decode by its record's id.
        #[cfg(feature = "follower")]
        let held = held.filter(|held| held.door().is_some());
        let pair = held.and_then(|held| held.target().pair);
        Some(pair.map_or_else(|| worker_id(decode), |pair| pair.decode_id))
    }

    /// `true`: its host keeps the placement or its sides to the request's end and says its events;
    /// `false`: nobody hears one, and the host may let the placement go.
    #[must_use]
    pub fn owes_events(&self) -> bool {
        match self.held.guard() {
            #[cfg(feature = "follower")]
            Some(held) => held.owes() || self.encoders.owes_tell(),
            #[cfg(not(feature = "follower"))]
            Some(held) => held.owes(),
            None => self.encoders.owes(),
        }
    }

    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn leased(&self) -> bool {
        self.held.guard().is_some()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn listed_as(&self) -> Option<(u64, u64, crate::engine::Target)> {
        let held = self.held.guard()?;
        let leased = held.lease()?;
        let seed = held.decision().trace().seed;
        Some((seed, leased.lease.id.0, *held.target()))
    }

    #[cfg(feature = "follower")]
    pub(crate) fn waits_put_out(&self) -> Option<Arc<Mark>> {
        self.held.guard()?.waits_put_out()
    }

    /// A host asks this before [`Self::decode_again`], which refuses by name on `false` with no
    /// decision made.
    #[must_use]
    pub fn decode_chosen(&self) -> bool {
        self.held.guard().is_some_and(DecisionGuard::decode_chosen)
    }

    /// Call it after the prefill's send and before its end: a decode still chosen at the prefill's
    /// end leaves with it.
    pub fn decode_again(&mut self, request: &PlaceRequest<'_>) -> Result<(), Unplaced> {
        self.decode_taken(request, None).map(|_| ())
    }

    /// [`Self::decode_again`], also answering the routing key the call's decision read where it
    /// differs from the first decision's: the host counts the decode under it from then on.
    pub fn decode_again_keyed<'k>(
        &mut self,
        request: &PlaceRequest<'k>,
    ) -> Result<Option<&'k str>, Unplaced> {
        self.decode_taken(request, None).map(|(_, key)| key)
    }

    /// `counted` is the fingerprint of the key the host's load guard counts the request under on
    /// its first decode, `0` for no key; `None` goes by the key the pair's first decision read.
    pub(crate) fn decode_taken<'k>(
        &mut self,
        request: &PlaceRequest<'k>,
        counted: Option<u64>,
    ) -> Result<(&Arc<dyn Worker>, Option<&'k str>), Unplaced> {
        let Some(held) = self.held.guard_mut() else {
            let refused = DecisionRefused::Decode(DecodeRefused::NotChosen);
            return Err(Unplaced::Refused(refused));
        };
        // The decode session before the call: where the call leaves another, it read another key
        // than the pair's first decision read.
        let first = held.decode_session();
        let prefill = &self.worker;
        let encode_overload = self.encoders.overload_lifted();
        let (decode, key) =
            InProcess::decode_placed(held, request, prefill, self.named, counted, encode_overload)?;
        let key = key.filter(|_| held.decode_session() != first);
        // The tell read the first decode's row: the taken decode's end is told nobody unless the
        // call's holder reads its row (`Self::tells_decode`).
        #[cfg(feature = "follower")]
        if let Some(tell) = self.encoders.tell() {
            tell.names_decode(None);
        }
        Ok((self.decode.insert(decode), key))
    }

    /// Between this half and the second, [`Self::decode_chosen`] answers `false`, and a send of the
    /// decode says nothing and ends the call.
    #[cfg(feature = "follower")]
    pub fn decode_asked<'k, G: Generation>(
        &mut self,
        objects: &'k Objects<G>,
        request: &PlaceRequest<'_>,
        wait: Duration,
    ) -> impl Future<Output = DecodeAsked<'k, G>> + Send + use<'k, G> {
        let named = self.named;
        DecodeAsked::of(self.held.guard_mut(), objects, request, wait, named).answered()
    }

    #[cfg(feature = "follower")]
    pub(crate) fn decode_parts(&mut self) -> DecodeParts<'_> {
        (&self.worker, &mut self.decode, self.held.guard_mut())
    }

    /// Places the pair's decode by the answer [`Self::decode_asked`] waited for.
    #[cfg(feature = "follower")]
    pub fn decode_placed<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> Result<(), Unplaced> {
        asked.placed(self, request, &mut None, None).map(|_| ())
    }

    /// [`Self::decode_placed`], and beside its answer why the call gave a pick up: for a host that
    /// counts or logs it.
    #[cfg(feature = "follower")]
    pub fn decode_placed_saying<G: Generation>(
        &mut self,
        asked: DecodeAsked<'_, G>,
        request: &PlaceRequest<'_>,
    ) -> (Result<(), Unplaced>, Option<GivenUp>) {
        let mut gave_up = None;
        let placed = asked.placed(self, request, &mut gave_up, None).map(|_| ());
        (placed, gave_up)
    }

    pub(super) fn dispatch_deadline(&self) -> Option<Instant> {
        self.held.guard()?.dispatch_deadline()
    }

    #[cfg(feature = "follower")]
    pub(super) fn try_sent_on_session(
        &mut self,
        side: Side,
        expected: u64,
    ) -> Result<(), (SessionGone, Option<DeferredClose>)> {
        let Some(held) = self.held.guard_mut() else {
            self.encoders.send_said(side);
            return Ok(());
        };
        let pair = held.pairs();
        match side {
            Side::Encode => Ok(()),
            Side::Decode if pair => {
                debug_assert!(
                    !held.later_ended(),
                    "a pair's decode is sent behind the end of both its sides: where it stood \
                     chosen, its send or its second ask is said before the prefill's end"
                );
                held.try_dispatched_decode_on_session(expected, Instant::now())
            }
            Side::Single | Side::Prefill | Side::Decode => {
                held.try_dispatched_on_session(expected, Instant::now())
            }
        }
    }

    /// A pair's decode still chosen when its prefill's end was said left with that end: its send
    /// then says nothing and the decode runs unbooked.
    pub fn sent(&mut self, side: Side) {
        let Some(held) = self.held.guard_mut() else {
            self.encoders.send_said(side);
            return;
        };
        let pair = held.pairs();
        match side {
            Side::Encode => {}
            Side::Decode if pair => {
                debug_assert!(
                    !held.later_ended(),
                    "a pair's decode is sent behind the end of both its sides: where it stood \
                     chosen, its send or its second ask is said before the prefill's end"
                );
                held.dispatched_decode(Instant::now());
            }
            Side::Single | Side::Prefill | Side::Decode => held.dispatched(Instant::now()),
        }
    }

    /// A host that holds its own [`WorkerLoadGuard`] beside the placement acquires each guard here
    /// (or via [`Self::guard_ahead`]) instead of constructing a raw one.
    #[must_use = "dropping the returned guard releases the worker's in-flight load at once"]
    pub fn guard(&mut self, key: Option<&str>) -> WorkerLoadGuard {
        let unsent = match self.held.guard() {
            Some(held) => held.is_unsent(),
            None => self.encoders.owes_send(),
        };
        let target = self.in_flight_target();
        if unsent {
            let booking = self.in_flight_booking_key();
            let (guard, _) = match booking
                .map(|(door, _)| door)
                .or_else(|| target.map(|(door, ..)| door))
            {
                Some(door) => door.pair_primary_guard(
                    booking.map(|(_, key)| key),
                    target.map(|(_, wr, _)| wr),
                    false,
                    || WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
                ),
                None => (
                    WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
                    None,
                ),
            };
            let hold = target.and_then(|(door, (worker, rank), lease)| {
                InProcess::primary_guard_added(door, worker, rank, lease)
            });
            self.sent(self.decode.as_ref().map_or(Side::Single, |_| Side::Prefill));
            if let Some(hold) = hold {
                return guard.keeping_with_release(Box::new(hold));
            }
            if let Some((door, (worker, rank), _)) = target {
                return guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)));
            }
            return guard;
        }
        let guard = WorkerLoadGuard::with_key(Arc::clone(&self.worker), key);
        if let Some((door, (worker, rank), lease)) = target {
            if let Some(hold) = InProcess::in_flight_guard_added(door, worker, rank, lease) {
                return guard.keeping_with_release(Box::new(hold));
            }
            return guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)));
        }
        guard
    }

    /// If the returned guard drops while the placement is still unsent, its release moves the unit
    /// back to the booking.
    #[must_use = "dropping the returned guard releases the worker's in-flight load at once"]
    pub fn guard_ahead(&self, key: Option<&str>) -> WorkerLoadGuard {
        let unsent = match self.held.guard() {
            Some(held) => held.is_unsent(),
            None => self.encoders.owes_send(),
        };
        let target = self.in_flight_target();
        if !unsent {
            let guard = WorkerLoadGuard::with_key(Arc::clone(&self.worker), key);
            if let Some((door, (worker, rank), lease)) = target {
                if let Some(hold) = InProcess::in_flight_guard_added(door, worker, rank, lease) {
                    return guard.keeping_with_release(Box::new(hold));
                }
                return guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)));
            }
            return guard;
        }
        let booking = self.in_flight_booking_key();
        let door = booking
            .map(|(door, _)| door)
            .or_else(|| target.map(|(door, ..)| door));
        let (guard, paired) = match door {
            Some(door) => door.pair_primary_guard(
                booking.map(|(_, key)| key),
                target.map(|(_, wr, _)| wr),
                true,
                || WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
            ),
            None => (
                WorkerLoadGuard::with_key(Arc::clone(&self.worker), key),
                None,
            ),
        };
        let hold = target.and_then(|(door, (worker, rank), lease)| {
            InProcess::primary_guard_added(door, worker, rank, lease)
        });
        let has_hold = hold.is_some();
        let guard = match paired {
            Some(state) => {
                guard.keeping_with_release(Box::new(AheadGuard::new(state, target, has_hold)))
            }
            None => match target {
                Some((door, (worker, rank), _)) if !has_hold => {
                    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)))
                }
                _ => guard,
            },
        };
        match hold {
            Some(hold) => guard.keeping_with_release(Box::new(hold)),
            None => guard,
        }
    }

    /// An end said of a side whose send was never said says the send first, at the same instant.
    pub fn ended(&mut self, side: Side, outcome: Outcome) {
        self.end(side, outcome, Instant::now);
    }

    pub(super) fn reported(&mut self, side: Side, outcome: Outcome, at: Instant) {
        let Some(held) = self.held.guard() else {
            self.encoders.riders_end(side, Some(&outcome), || at);
            return;
        };
        let outcome = Outcome {
            duration_micros: held.since_sent(side, at),
            ..outcome
        };
        self.end(side, outcome, || at);
    }

    #[cfg(feature = "follower")]
    pub(super) fn reported_prefill_deferred(
        &mut self,
        outcome: Outcome,
        at: Instant,
    ) -> Option<DeferredClose> {
        let Some(held) = self.held.guard() else {
            self.encoders
                .riders_end(Side::Prefill, Some(&outcome), || at);
            return None;
        };
        let outcome = Outcome {
            duration_micros: held.since_sent(Side::Prefill, at),
            ..outcome
        };
        if self.encoders.rides() {
            let told = Outcome {
                side: Side::Prefill,
                served: WorkerId(0),
                ..outcome
            };
            self.encoders.riders_end(Side::Prefill, Some(&told), || at);
        }
        let held = self.held.guard_mut()?;
        let outcome = Outcome {
            side: Side::Prefill,
            served: held.target().id,
            ..outcome
        };
        held.completed_prefill_deferred(&outcome, at)
    }

    fn end(&mut self, side: Side, outcome: Outcome, at: impl FnOnce() -> Instant + Copy) {
        // The tell reads a copy with no served worker: it names the controller's row.
        #[cfg(feature = "follower")]
        if self.encoders.rides() {
            let told = Outcome {
                side,
                served: WorkerId(0),
                ..outcome
            };
            self.encoders.riders_end(side, Some(&told), at);
        }
        let Some(held) = self.held.guard_mut() else {
            #[cfg(not(feature = "follower"))]
            self.encoders.riders_end(side, None, at);
            return;
        };
        let target = *held.target();
        let served = match (side, target.pair) {
            (Side::Encode, _) => return,
            (Side::Decode, Some(pair)) => pair.decode_id,
            _ => target.id,
        };
        let outcome = Outcome {
            side,
            served,
            ..outcome
        };
        held.completed(&outcome, at());
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/placement/tests.rs"]
mod tests;
