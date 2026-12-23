//! A placement's answer as the request's load guard takes it; where the engine placed the request,
//! the guard keeps the engine's side of the placement to the request's end.

use std::{
    any::Any,
    cell::Cell,
    fmt,
    ops::{Deref, DerefMut},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use parking_lot::{Mutex, MutexGuard};
use smg_worker::identity::basic::{BasicWorker, GuardKept, RuntimeType, Worker, WorkerLoadGuard};

use super::{
    ahead_guard::AheadGuard,
    placement::{DropTarget, Encoders, SendOwed},
    placement_side::{reported, GuardedSide, InFlightTarget, RequestEnd},
    rank_credit::RankSend,
    Placement, PlacementSide, SideEnd,
};
#[cfg(feature = "follower")]
use crate::engine::WithoutController;
use crate::{
    document::spec::routing_key::ISSUED_BYTES,
    engine::{
        framework::admission::{booked, AheadState},
        in_process::{GuardHold, InFlightDrop, InProcess},
        IssuedSession,
    },
};

/// What a route states of its request for the engine alone, beyond what the host's own inputs
/// hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stated {
    /// One answer's limit, whatever the request's count of samples or prompts. Zero states none.
    pub max_output_tokens: u32,
    /// Zero states none: under a spec that states a priority or reads one, the engine then makes
    /// the request's priority itself.
    pub priority: i32,
    /// [`fingerprint`](crate::engine::fingerprint) of the tenant's id. Zero states none.
    pub tenant: u64,
    /// Zero states none.
    pub body_tokens: u32,
}

impl Stated {
    /// A record that states nothing, for a caller that parsed no body.
    #[inline]
    pub fn nothing() -> Self {
        Self::default()
    }

    /// A record that states only the body's output limit `limit` (`None`: none).
    #[inline]
    pub fn of_limit(limit: Option<u32>) -> Self {
        Self {
            max_output_tokens: limit.unwrap_or(0),
            ..Self::default()
        }
    }

    /// This record for a request of the tenant whose fingerprint is `tenant` (zero: none), at the
    /// priority band `priority` its host states (zero: none).
    #[inline]
    #[must_use]
    pub fn of_caller(mut self, tenant: u64, priority: i32) -> Self {
        self.tenant = tenant;
        self.priority = priority;
        self
    }

    /// This record with the output limit `limit` where it is `Some`, and its own limit otherwise.
    #[inline]
    #[must_use]
    pub fn limited(mut self, limit: Option<u32>) -> Self {
        if let Some(limit) = limit {
            self.max_output_tokens = limit;
        }
        self
    }

    /// This record for a request whose body its host sizes at `tokens` tokens over all its prompts.
    #[inline]
    #[must_use]
    pub fn sized(mut self, tokens: u32) -> Self {
        self.body_tokens = tokens;
        self
    }
}

/// A selected prefill/decode pair: each worker as a [`Placed`], and the prefill worker's runtime.
#[non_exhaustive]
pub struct PlacedPair {
    pub prefill: Placed,
    pub decode: Placed,
    pub runtime: RuntimeType,
}

impl PlacedPair {
    /// The pair of the answers `prefill` and `decode`, with the prefill worker's runtime.
    #[inline(always)]
    pub fn of(prefill: Placed, decode: Placed, runtime: RuntimeType) -> Self {
        Self {
            prefill,
            decode,
            runtime,
        }
    }

    /// The pair the engine placed, each worker with its own side of the placement where it has one;
    /// `None` where the placement holds no decode worker or decode side.
    pub fn by_engine(placement: Placement<'_>, stated: Stated) -> Option<Self> {
        // The prefill carries the count for whichever leg goes out first.
        #[cfg(feature = "follower")]
        let owed = placement.without_controller();
        if !placement.owes_events() {
            let drop_target = placement
                .in_flight_target()
                .map(|(d, r, _)| DropTarget(d, r));
            let decode_drop = placement
                .decode_in_flight_target()
                .map(|(d, r, _)| DropTarget(d, r));
            let Placement {
                worker: prefill,
                decode,
                routing_key,
                ..
            } = placement;
            let runtime = prefill.metadata().spec.runtime_type;
            let mut prefill = Placed::by_engine(prefill, None, routing_key);
            if let Some(target) = drop_target {
                match prefill.engine.as_deref_mut() {
                    Some(Kept::Engine(e)) => {
                        *e.side.get_mut() = SideSlot::DropOnly(target);
                    }
                    _ => prefill.engine = KeptSlot::new(Kept::Drop(target, Owed::default())),
                }
            }
            let mut decode = Placed::stating(decode?, routing_key, stated);
            if let Some(target) = decode_drop {
                match decode.engine.as_deref_mut() {
                    Some(Kept::Engine(e)) => {
                        *e.side.get_mut() = SideSlot::DropOnly(target);
                    }
                    _ => decode.engine = KeptSlot::new(Kept::Drop(target, Owed::default())),
                }
            }
            #[cfg(feature = "follower")]
            let prefill = prefill.counting(owed);
            return Some(Self {
                prefill,
                decode,
                runtime,
            });
        }
        let routing_key = placement.routing_key;
        let prefill = Arc::clone(&placement.worker);
        let decode = placement.decode.clone()?;
        let runtime = prefill.metadata().spec.runtime_type;
        let sides = placement.kept().pair_sides();
        let prefill_side = Box::new(sides.0);
        #[expect(
            clippy::question_mark,
            reason = "asked through `?`, a side is copied whole once more on the way"
        )]
        let decode_side = match sides.1 {
            Some(side) => Box::new(side),
            None => return None,
        };
        let prefill = Placed::by_side(prefill, prefill_side, routing_key, Stated::nothing());
        #[cfg(feature = "follower")]
        let prefill = prefill.counting(owed);
        Some(Self {
            prefill,
            decode: Placed::by_side(decode, decode_side, routing_key, stated),
            runtime,
        })
    }
}

/// A worker a placement picked, as the placement functions answer it: the request's worker, and
/// what the request's load guard takes from the answer ([`Placed::guard`]).
#[derive(Debug)]
pub struct Placed {
    worker: Arc<dyn Worker>,
    engine: KeptSlot,
}

#[derive(Debug, Default)]
struct KeptSlot(Option<Box<Kept>>);

thread_local! {
    static KEPT_SLOT: Cell<Option<Box<Kept>>> = const { Cell::new(None) };
}

const _: () = assert!(!std::mem::needs_drop::<OwedSend>());

#[cold]
#[inline(never)]
fn runtime_state_absent(worker: &dyn Worker) -> bool {
    worker.runtime_state().is_none()
}

#[inline(always)]
pub(super) fn is_unobservable(worker: &dyn Worker) -> bool {
    let object: &dyn Any = worker;
    !object.is::<BasicWorker>() && runtime_state_absent(worker)
}

#[inline(always)]
fn overwrite_send(mut boxed: Box<Kept>, owed: OwedSend) -> Box<Kept> {
    if let Kept::Send(slot) = &mut *boxed {
        *slot = owed;
    } else {
        *boxed = Kept::Send(owed);
    }
    boxed
}

#[cold]
#[inline(never)]
fn alloc_send(owed: OwedSend) -> Box<Kept> {
    Box::new(Kept::Send(owed))
}

impl Deref for KeptSlot {
    type Target = Option<Box<Kept>>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for KeptSlot {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl KeptSlot {
    #[inline]
    fn new(kept: Kept) -> Self {
        Self(Some(Box::new(kept)))
    }

    #[inline(always)]
    fn send(owed: OwedSend) -> Self {
        if let Ok(Some(boxed)) = KEPT_SLOT.try_with(Cell::take) {
            return Self(Some(overwrite_send(boxed, owed)));
        }
        Self(Some(alloc_send(owed)))
    }
}

#[inline(never)]
fn drop_kept(boxed: Box<Kept>) {
    if matches!(*boxed, Kept::Send(_)) {
        let _ = KEPT_SLOT.try_with(|s| s.replace(Some(boxed)));
    }
}

impl Drop for KeptSlot {
    #[inline]
    fn drop(&mut self) {
        if let Some(boxed) = self.0.take() {
            drop_kept(boxed);
        }
    }
}

#[derive(Debug)]
struct OwedSend {
    send: SendOwed,
    sent: AtomicBool,
    unobservable: bool,
}

struct UnleasedEnd {
    door: &'static InProcess,
    sent: RankSend,
    ends: u32,
}

impl GuardKept for UnleasedEnd {
    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }
}

impl Drop for UnleasedEnd {
    fn drop(&mut self) {
        self.door.sent_ended(self.sent, self.ends);
    }
}

impl OwedSend {
    #[inline]
    fn of(send: SendOwed, unobservable: bool) -> Self {
        Self {
            send,
            sent: AtomicBool::new(false),
            unobservable,
        }
    }

    fn into_slot(self, worker: Arc<dyn Worker>) -> SideSlot {
        if self.sent.load(Ordering::Acquire) {
            return SideSlot::Sent(Some((
                self.send.door(),
                self.send.target(),
                None,
                booked::FIRST_POOL,
            )));
        }
        let mut placement = Placement::alone(worker, "");
        placement.encoders = Encoders::from_send(self.send);
        SideSlot::Unsent(Box::new(placement.kept().sides().0))
    }

    #[cold]
    #[inline(never)]
    fn attach_end(&self, guard: WorkerLoadGuard, ends: u32) -> WorkerLoadGuard {
        guard.keeping_with_release(Box::new(UnleasedEnd {
            door: self.send.door(),
            sent: self.send.end_record(),
            ends,
        }))
    }

    #[cold]
    #[inline(never)]
    fn attach_in_flight_drop(&self, guard: WorkerLoadGuard) -> WorkerLoadGuard {
        let door = self.send.door();
        let (worker, rank) = self.send.target();
        if guard.has_kept::<InFlightDrop>(|d| d.matches(door, worker, rank)) {
            return guard;
        }
        guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)))
    }

    #[cold]
    #[inline(never)]
    fn extra_guard(&self, guard: WorkerLoadGuard) -> WorkerLoadGuard {
        let door = self.send.door();
        let (worker, rank) = self.send.target();
        if door.reads_in_flight() {
            let _ = InProcess::in_flight_guard_added(
                door,
                worker,
                rank,
                None,
                booked::FIRST_POOL,
                None,
            );
        }
        self.attach_in_flight_drop(guard)
    }

    #[cold]
    #[inline(never)]
    fn ahead(&self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        if self.sent.load(Ordering::Acquire) {
            return WorkerLoadGuard::with_key(worker, key);
        }
        let door = self.send.door();
        let (worker_id, rank) = self.send.target();
        let (guard, _) = door.pair_primary_guard(
            None,
            booked::FIRST_POOL,
            Some((worker_id, rank)),
            true,
            || WorkerLoadGuard::with_key(worker, key),
        );
        guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker_id, rank)))
    }

    #[inline]
    fn guard(&self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        self.send(WorkerLoadGuard::with_key(worker, key))
    }

    #[inline]
    fn send(&self, guard: WorkerLoadGuard) -> WorkerLoadGuard {
        if self.sent.swap(true, Ordering::AcqRel) {
            return self.extra_guard(guard);
        }
        let sent = self.send.sent_at(Instant::now());
        let mut ends = 0;
        let reads_in_flight = self.send.door().sent(|e| {
            ends = e;
            sent
        });
        if ends != 0 {
            return self.attach_end(guard, ends);
        }
        if reads_in_flight || self.unobservable {
            return self.attach_in_flight_drop(guard);
        }
        guard
    }
}

#[cold]
#[inline(never)]
fn attach_in_flight(target: DropTarget, guard: WorkerLoadGuard) -> WorkerLoadGuard {
    let (door, (worker_id, rank)) = (target.0, target.1);
    if guard.has_kept::<InFlightDrop>(|d| d.matches(door, worker_id, rank)) {
        return guard;
    }
    let _ = InProcess::replica_guard_added(door, worker_id, rank, None, booked::FIRST_POOL, None);
    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker_id, rank)))
}

#[derive(Debug)]
enum Kept {
    Engine(ByEngine),
    Send(OwedSend),
    Drop(DropTarget, Owed),
    #[cfg(feature = "follower")]
    Count(Owed),
}

impl Kept {
    fn key<'a>(&'a self, key: Option<&'a str>) -> Option<&'a str> {
        match self {
            Self::Engine(engine) => engine.key(key),
            Self::Send(_) => key,
            Self::Drop(..) => key,
            #[cfg(feature = "follower")]
            Self::Count(_) => key,
        }
    }

    #[inline(never)]
    fn send(&self, guard: WorkerLoadGuard, keeping_end: bool) -> WorkerLoadGuard {
        match self {
            Self::Engine(engine) => engine.send(guard, keeping_end),
            Self::Send(owed) => owed.send(guard),
            Self::Drop(target, _) => attach_in_flight(*target, guard),
            #[cfg(feature = "follower")]
            Self::Count(_) => guard,
        }
    }

    #[inline(never)]
    fn guard(
        &self,
        worker: Arc<dyn Worker>,
        key: Option<&str>,
        keeping_end: bool,
    ) -> WorkerLoadGuard {
        match self {
            Self::Engine(engine) => engine.guard(worker, key, keeping_end),
            Self::Send(owed) => owed.guard(worker, key),
            Self::Drop(t, _) => attach_in_flight(*t, WorkerLoadGuard::with_key(worker, key)),
            #[cfg(feature = "follower")]
            Self::Count(_) => WorkerLoadGuard::with_key(worker, key),
        }
    }

    #[inline(never)]
    fn ahead(&self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        match self {
            Self::Engine(engine) => engine.ahead(worker, engine.key(key)),
            Self::Send(owed) => owed.ahead(worker, key),
            Self::Drop(t, _) => attach_in_flight(*t, WorkerLoadGuard::with_key(worker, key)),
            #[cfg(feature = "follower")]
            Self::Count(_) => WorkerLoadGuard::with_key(worker, key),
        }
    }

    fn take_count(&self) -> CountAtSend {
        match self {
            Self::Engine(engine) => engine.owed.take(),
            Self::Send(_) => CountAtSend::default(),
            Self::Drop(_, owed) => owed.take(),
            #[cfg(feature = "follower")]
            Self::Count(owed) => owed.take(),
        }
    }

    fn engine(&self) -> Option<&ByEngine> {
        match self {
            Self::Engine(engine) => Some(engine),
            Self::Send(_) => None,
            Self::Drop(..) => None,
            #[cfg(feature = "follower")]
            Self::Count(_) => None,
        }
    }
}

#[cfg(feature = "follower")]
#[derive(Debug, Default)]
struct Owed(Option<Once>);

#[cfg(not(feature = "follower"))]
#[derive(Debug, Default)]
struct Owed(());

#[cfg(feature = "follower")]
#[derive(Debug)]
struct Once {
    count: WithoutController,
    taken: AtomicBool,
}

#[cfg(feature = "follower")]
impl Once {
    fn of(count: WithoutController) -> Self {
        Self {
            count,
            taken: AtomicBool::new(false),
        }
    }

    fn take(&self) -> Option<WithoutController> {
        (!self.taken.swap(true, Ordering::Relaxed)).then_some(self.count)
    }
}

impl Owed {
    #[cfg(feature = "follower")]
    fn of(count: WithoutController) -> Self {
        Self(Some(Once::of(count)))
    }

    #[cfg(feature = "follower")]
    #[inline]
    fn take(&self) -> CountAtSend {
        CountAtSend(self.0.as_ref().and_then(Once::take).map(Owing::Alone))
    }

    #[cfg(not(feature = "follower"))]
    #[expect(clippy::unused_self, reason = "the same call as under `follower`")]
    #[inline]
    fn take(&self) -> CountAtSend {
        CountAtSend::default()
    }
}

/// The count a request owes at its send: the function that hands a leg to its transport calls
/// [`Self::count`], so a path that returns before any send counts nothing, and a send that fails
/// to connect is counted.
#[cfg(feature = "follower")]
#[derive(Debug, Default)]
pub struct CountAtSend(Option<Owing>);

/// [`CountAtSend`] with no count to make: a host that runs under no controller.
#[cfg(not(feature = "follower"))]
#[derive(Debug, Default)]
pub struct CountAtSend(());

#[cfg(feature = "follower")]
#[derive(Debug)]
enum Owing {
    Alone(WithoutController),
    Shared(Arc<Once>),
}

impl CountAtSend {
    /// The only place the count is made: once per request, by the first leg that calls this.
    #[cfg_attr(
        not(feature = "follower"),
        expect(clippy::unused_self, reason = "no count is made without `follower`")
    )]
    #[inline]
    pub fn count(self) {
        #[cfg(feature = "follower")]
        {
            let count = match self.0 {
                Some(Owing::Alone(count)) => Some(count),
                Some(Owing::Shared(once)) => once.take(),
                None => None,
            };
            if let Some(count) = count {
                count.count();
            }
        }
    }

    /// This count, for `legs` legs that go out apart, such as a batch's sub-requests: the first of
    /// them to call [`Self::count`] makes it.
    #[cfg(feature = "follower")]
    pub fn legs(self, legs: usize) -> impl Iterator<Item = Self> + Send {
        let shared = self.0.map(|owing| match owing {
            Owing::Alone(count) => Arc::new(Once::of(count)),
            Owing::Shared(once) => once,
        });
        (0..legs).map(move |_| Self(shared.clone().map(Owing::Shared)))
    }

    /// A share of this count, for a leg that goes out beside the legs this value goes on to: the
    /// first of them to call [`Self::count`] makes it.
    #[must_use]
    pub fn share(&mut self) -> Self {
        let mut shares = std::mem::take(self).legs(2);
        *self = shares.next().unwrap_or_default();
        shares.next().unwrap_or_default()
    }

    /// `legs` counts that make nothing, one for each leg.
    #[cfg(not(feature = "follower"))]
    #[expect(clippy::unused_self, reason = "the same call as under `follower`")]
    pub fn legs(self, legs: usize) -> impl Iterator<Item = Self> + Send {
        (0..legs).map(|_| Self::default())
    }
}

enum SideSlot {
    Unsent(Box<PlacementSide>),
    Sent(Option<InFlightTarget>),
    DropOnly(DropTarget),
}

impl fmt::Debug for SideSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsent(side) => f.debug_tuple("Unsent").field(side).finish(),
            Self::Sent(target) => f
                .debug_tuple("Sent")
                .field(&target.map(|(_, rank, ..)| rank))
                .finish(),
            Self::DropOnly(target) => f.debug_tuple("DropOnly").field(&target.1).finish(),
        }
    }
}

impl SideSlot {
    fn of(side: Option<Box<PlacementSide>>) -> Self {
        match side {
            Some(side) => Self::Unsent(side),
            None => Self::Sent(None),
        }
    }

    fn is_unsent(&self) -> bool {
        matches!(self, Self::Unsent(_))
    }

    fn unleased_drop(&self) -> Option<DropTarget> {
        match *self {
            Self::DropOnly(target) => Some(target),
            Self::Sent(Some((door, rank, None, _))) => Some(DropTarget(door, rank)),
            Self::Unsent(_) | Self::Sent(_) => None,
        }
    }

    fn as_unsent(&self) -> Option<&PlacementSide> {
        match self {
            Self::Unsent(side) => Some(side),
            Self::Sent(_) | Self::DropOnly(_) => None,
        }
    }

    #[cfg(feature = "follower")]
    fn as_deref(&self) -> Option<&PlacementSide> {
        self.as_unsent()
    }

    fn as_mut(&mut self) -> Option<&mut Box<PlacementSide>> {
        match self {
            Self::Unsent(side) => Some(side),
            Self::Sent(_) | Self::DropOnly(_) => None,
        }
    }

    fn take_unsent(&mut self) -> Option<Box<PlacementSide>> {
        if self.is_unsent() {
            match std::mem::replace(self, Self::Sent(None)) {
                Self::Unsent(side) => Some(side),
                Self::Sent(_) | Self::DropOnly(_) => None,
            }
        } else {
            None
        }
    }

    fn take_for_send(
        &mut self,
    ) -> Result<(Box<PlacementSide>, Option<InFlightTarget>), Option<InFlightTarget>> {
        match std::mem::replace(self, Self::Sent(None)) {
            Self::Unsent(side) => {
                let target = side.in_flight_target();
                *self = Self::Sent(target);
                Ok((side, target))
            }
            Self::Sent(target) => {
                *self = Self::Sent(target);
                Err(target)
            }
            Self::DropOnly(target) => {
                *self = Self::DropOnly(target);
                Err(None)
            }
        }
    }
}

#[derive(Debug)]
struct ByEngine {
    side: Mutex<SideSlot>,
    end: Mutex<SideEnd>,
    named: Named,
    stated: Stated,
    owed: Owed,
}

#[derive(Clone, Debug)]
struct IssuedId {
    id: [u8; ISSUED_BYTES],
    under: Box<str>,
}

#[derive(Debug)]
enum Named {
    Key(Box<str>),
    Rare(Box<Rare>),
}

#[derive(Debug)]
struct Rare {
    key: Option<Box<str>>,
    issued: Option<IssuedId>,
}

impl Named {
    fn of(key: Option<&str>) -> Self {
        match key {
            None => Self::Key(Box::default()),
            Some("") => Self::Rare(Box::new(Rare {
                key: Some(Box::default()),
                issued: None,
            })),
            Some(key) => Self::Key(key.into()),
        }
    }

    #[inline]
    fn key(&self) -> Option<&str> {
        match self {
            Self::Key(key) => (!key.is_empty()).then_some(&**key),
            Self::Rare(rare) => rare.key.as_deref(),
        }
    }

    fn issued(&self) -> Option<&IssuedId> {
        match self {
            Self::Key(_) => None,
            Self::Rare(rare) => rare.issued.as_ref(),
        }
    }

    fn issue(&mut self, issued: IssuedId) {
        match self {
            Self::Rare(rare) => rare.issued = Some(issued),
            Self::Key(key) => {
                let key = std::mem::take(key);
                *self = Self::Rare(Box::new(Rare {
                    key: (!key.is_empty()).then_some(key),
                    issued: Some(issued),
                }));
            }
        }
    }
}

impl From<Arc<dyn Worker>> for Placed {
    #[inline]
    fn from(worker: Arc<dyn Worker>) -> Self {
        Self {
            worker,
            engine: KeptSlot(None),
        }
    }
}

impl<'a> TryFrom<Placement<'a>> for Placed {
    type Error = Placement<'a>;

    #[inline(always)]
    fn try_from(mut placement: Placement<'a>) -> Result<Self, Self::Error> {
        if placement.decode.is_some() {
            return Err(placement);
        }
        if !placement.owes_events() {
            #[cfg(feature = "follower")]
            let owed = placement.without_controller();
            let Placement {
                worker,
                routing_key,
                ..
            } = placement;
            let placed = Self::by_engine(worker, None, routing_key);
            #[cfg(feature = "follower")]
            let placed = placed.counting(owed);
            return Ok(placed);
        }
        if placement.held.guard().is_none() && placement.routing_key.is_none() {
            if let Some(send) = placement.encoders.take_unsent_send() {
                let unobservable = is_unobservable(placement.worker.as_ref());
                return Ok(Self {
                    worker: placement.worker,
                    engine: KeptSlot::send(OwedSend::of(send, unobservable)),
                });
            }
        }
        Ok(Self::from_owed_placement(placement))
    }
}

#[cfg(any(test, feature = "test-util"))]
impl<W: Worker + 'static> From<Arc<W>> for Placed {
    fn from(worker: Arc<W>) -> Self {
        let worker: Arc<dyn Worker> = worker;
        Self::from(worker)
    }
}

impl Deref for Placed {
    type Target = dyn Worker;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.worker.as_ref()
    }
}

impl Placed {
    #[inline(never)]
    fn from_owed_placement(placement: Placement<'_>) -> Self {
        #[cfg(feature = "follower")]
        let owed = placement.without_controller();
        let (worker, key) = (Arc::clone(&placement.worker), placement.routing_key);
        let boxed = Box::new_uninit();
        let side = Box::write(boxed, placement.kept().sides().0);
        let placed = Self::by_engine(worker, Some(side), key);
        #[cfg(feature = "follower")]
        let placed = placed.counting(owed);
        placed
    }

    /// The answer for a request the engine placed: its worker, the engine's side where the engine
    /// is owed the request's events, and the routing value.
    #[inline]
    pub fn by_engine(
        worker: Arc<dyn Worker>,
        side: Option<Box<PlacementSide>>,
        routing_key: Option<&str>,
    ) -> Self {
        if side.is_none() && routing_key.is_none() {
            return Self::from(worker);
        }
        Self::by_engine_kept(worker, side, routing_key)
    }

    #[inline(never)]
    fn by_engine_kept(
        worker: Arc<dyn Worker>,
        side: Option<Box<PlacementSide>>,
        routing_key: Option<&str>,
    ) -> Self {
        Self {
            worker,
            engine: KeptSlot::new(Kept::Engine(ByEngine {
                side: Mutex::new(SideSlot::of(side)),
                end: Mutex::default(),
                named: Named::of(routing_key),
                stated: Stated::nothing(),
                owed: Owed::default(),
            })),
        }
    }

    fn stating(worker: Arc<dyn Worker>, routing_key: Option<&str>, stated: Stated) -> Self {
        if routing_key.is_none() && stated == Stated::nothing() {
            return Self::from(worker);
        }
        Self {
            worker,
            engine: KeptSlot::new(Kept::Engine(ByEngine {
                side: Mutex::new(SideSlot::of(None)),
                end: Mutex::default(),
                named: Named::of(routing_key),
                stated,
                owed: Owed::default(),
            })),
        }
    }

    fn by_side(
        worker: Arc<dyn Worker>,
        side: Box<PlacementSide>,
        routing_key: Option<&str>,
        stated: Stated,
    ) -> Self {
        Self {
            worker,
            engine: KeptSlot::new(Kept::Engine(ByEngine {
                side: Mutex::new(SideSlot::of(Some(side))),
                end: Mutex::default(),
                named: Named::of(routing_key),
                stated,
                owed: Owed::default(),
            })),
        }
    }

    /// This answer, owing the count of a placement its host made in its controller's stead
    /// ([`Placement::without_controller`]): its request's send makes it ([`Self::take_count`]).
    #[cfg(feature = "follower")]
    #[inline]
    #[must_use]
    pub fn counting(self, owed: Option<WithoutController>) -> Self {
        match owed {
            None => self,
            Some(owed) => self.counting_owed(owed),
        }
    }

    #[cfg(feature = "follower")]
    #[cold]
    #[inline(never)]
    fn counting_owed(mut self, owed: WithoutController) -> Self {
        let owed = Owed::of(owed);
        match self.engine.0.as_deref_mut() {
            None => {
                self.engine = KeptSlot::new(Kept::Count(owed));
                return self;
            }
            Some(Kept::Engine(engine)) => {
                engine.owed = owed;
                return self;
            }
            Some(Kept::Count(kept)) => {
                *kept = owed;
                return self;
            }
            Some(Kept::Drop(_, kept)) => {
                *kept = owed;
                return self;
            }
            Some(Kept::Send(_)) => {}
        }
        let slot = match self.engine.0.take().map(|b| *b) {
            Some(Kept::Send(send)) => send.into_slot(Arc::clone(&self.worker)),
            _ => SideSlot::of(None),
        };
        self.engine = KeptSlot::new(Kept::Engine(ByEngine {
            side: Mutex::new(slot),
            end: Mutex::default(),
            named: Named::of(None),
            stated: Stated::nothing(),
            owed,
        }));
        self
    }

    /// The count this answer owes, for the line that hands its request to the transport
    /// ([`CountAtSend::count`]).
    #[inline]
    pub fn take_count(&self) -> CountAtSend {
        match self.engine.as_deref() {
            Some(kept) => kept.take_count(),
            None => CountAtSend::default(),
        }
    }

    /// A load guard made from this handle keeps no placement: the request's guard comes from
    /// [`Self::guard`].
    #[inline]
    pub fn worker(&self) -> &Arc<dyn Worker> {
        &self.worker
    }

    /// The dispatch deadline a remote controller gave this answer's unsent lease, if any.
    #[must_use]
    pub fn dispatch_deadline(&self) -> Option<Instant> {
        let engine = self.engine.as_deref()?.engine()?;
        engine.side.lock().as_unsent()?.dispatch_deadline()
    }

    /// What the request stated for the engine alone ([`Stated`]) at the decision that made this
    /// answer; only a pair's decode the engine placed holds more than nothing.
    #[inline]
    pub fn stated(&self) -> Stated {
        match self.engine.as_deref() {
            Some(Kept::Engine(engine)) => engine.stated,
            _ => Stated::nothing(),
        }
    }

    /// This answer with the session id `issued` holds, where it holds one.
    #[must_use]
    pub fn issuing(mut self, issued: &IssuedSession<'_>) -> Self {
        let Some((id, under)) = issued.issued() else {
            return self;
        };
        let issued = IssuedId {
            id: *id,
            under: under.into(),
        };
        if let Some(Kept::Engine(engine)) = self.engine.0.as_deref_mut() {
            engine.named.issue(issued);
            return self;
        }
        let (slot, owed) = match self.engine.0.take().map(|kept| *kept) {
            Some(Kept::Send(send)) => (send.into_slot(Arc::clone(&self.worker)), Owed::default()),
            Some(Kept::Drop(target, owed)) => (SideSlot::DropOnly(target), owed),
            #[cfg(feature = "follower")]
            Some(Kept::Count(owed)) => (SideSlot::of(None), owed),
            _ => (SideSlot::of(None), Owed::default()),
        };
        let mut named = Named::of(None);
        named.issue(issued);
        self.engine = KeptSlot::new(Kept::Engine(ByEngine {
            side: Mutex::new(slot),
            end: Mutex::default(),
            named,
            stated: Stated::nothing(),
            owed,
        }));
        self
    }

    /// Thirty-two lowercase hex digits.
    #[must_use]
    pub fn issued_session(&self) -> Option<&str> {
        let issued = self.engine.as_deref()?.engine()?.named.issued()?;
        std::str::from_utf8(&issued.id).ok()
    }

    /// The header the issued id goes back under: the one the request's binding reads the id from,
    /// as the call that issued it named the header.
    #[must_use]
    pub fn issued_session_header(&self) -> Option<&str> {
        let issued = self.engine.as_deref()?.engine()?.named.issued()?;
        Some(&issued.under)
    }

    /// The request's load guard on the placed worker: it raises the worker's load now and lowers it
    /// when it is dropped.
    #[inline]
    pub fn guard(&self, key: Option<&str>) -> WorkerLoadGuard {
        let worker = Arc::clone(&self.worker);
        match &*self.engine {
            None => WorkerLoadGuard::with_key(worker, key),
            Some(kept) => kept.guard(worker, key, false),
        }
    }

    /// The end of a request waits for every handle on it, so an answer that keeps one and outlives
    /// its guard holds that end back until it reports or is dropped.
    #[inline]
    pub fn guard_keeping_end(&self, key: Option<&str>) -> WorkerLoadGuard {
        let worker = Arc::clone(&self.worker);
        match &*self.engine {
            None => WorkerLoadGuard::with_key(worker, key),
            Some(kept) => kept.guard(worker, key, true),
        }
    }

    /// [`Self::guard`] for a caller that keeps nothing else of the answer: the worker's handle
    /// moves into the guard.
    #[cfg(any(test, feature = "test-util"))]
    #[inline]
    pub fn into_guard(self, key: Option<&str>) -> WorkerLoadGuard {
        match &*self.engine {
            None => WorkerLoadGuard::with_key(self.worker, key),
            Some(kept) => kept.guard(self.worker, key, false),
        }
    }

    /// A guard dropped unsent says nothing: the answer's own drop lets its side go, which the
    /// engine hears as a release.
    #[inline]
    pub fn ahead(&self, key: Option<&str>) -> WorkerLoadGuard {
        let worker = Arc::clone(&self.worker);
        match &*self.engine {
            None => WorkerLoadGuard::with_key(worker, key),
            Some(kept) => kept.ahead(worker, key),
        }
    }

    /// The request went out under `ahead`, a guard [`Self::ahead`] made: the engine hears the
    /// dispatch now, and the returned guard's drop ends the placement's side.
    #[inline]
    pub fn sent(&self, ahead: WorkerLoadGuard) -> WorkerLoadGuard {
        debug_assert!(
            ahead.counts(&self.worker),
            "a guard is sent on the answer it was made ahead of"
        );
        match &*self.engine {
            None => ahead,
            Some(kept) => kept.send(ahead, false),
        }
    }

    /// Whether this answer, sent as a pair's decode behind its prefill, still needs its ask
    /// ([`Self::decode_again`]) and its send said apart from its guard ([`Self::sent`]).
    #[inline]
    pub fn owed_behind_prefill(&self) -> bool {
        match self.engine.as_deref() {
            Some(Kept::Engine(_) | Kept::Send(_)) => true,
            #[cfg(feature = "follower")]
            Some(Kept::Count(_)) => false,
            Some(Kept::Drop(..)) => false,
            None => false,
        }
    }

    /// The handle on the end of the request this answer placed, from `ask` where the engine is owed
    /// the request's events, else an empty one.
    #[inline]
    pub fn end_of(&self, ask: impl FnOnce() -> RequestEnd) -> RequestEnd {
        match self.engine.as_deref() {
            Some(Kept::Engine(_)) => ask(),
            Some(Kept::Send(_)) => RequestEnd::default(),
            Some(Kept::Drop(..)) => RequestEnd::default(),
            #[cfg(feature = "follower")]
            Some(Kept::Count(_)) => RequestEnd::default(),
            None => RequestEnd::default(),
        }
    }

    /// Whether the request this answer placed tells the engine its end.
    #[inline]
    pub fn tells_end(&self) -> bool {
        match self.engine.as_deref() {
            Some(Kept::Engine(_) | Kept::Send(_)) => true,
            #[cfg(feature = "follower")]
            Some(Kept::Count(_)) => false,
            Some(Kept::Drop(..)) => false,
            None => false,
        }
    }

    /// Needs the guard made by [`Self::guard_keeping_end`]: behind any other guard the answer keeps
    /// no handle, and this says nothing.
    #[inline]
    pub fn ended(&self, status: u16, answered: impl FnOnce() -> bool) {
        if let Some(Kept::Engine(engine)) = self.engine.as_deref() {
            engine.ended(status, answered);
        }
    }

    /// This answer's worker, what it still owes its send ([`Unsent`]) and its count, for a pair's
    /// prefill whose load guard is made ahead of its send under the route's key.
    #[inline]
    pub fn unsent(self) -> (Arc<dyn Worker>, Option<Unsent>, CountAtSend) {
        let Some(kept) = self.engine.as_deref() else {
            return (self.worker, None, CountAtSend::default());
        };
        let count = kept.take_count();
        match kept {
            Kept::Engine(_) | Kept::Send(_) => (self.worker, Some(Unsent(self.engine)), count),
            Kept::Drop(..) => (self.worker, Some(Unsent(self.engine)), count),
            #[cfg(feature = "follower")]
            Kept::Count(_) => (self.worker, None, count),
        }
    }

    /// The worker alone, for a caller that sends it no request: a bench's placement, a test.
    #[cfg(any(test, feature = "test-util"))]
    #[inline]
    pub fn into_worker(self) -> Arc<dyn Worker> {
        self.worker
    }

    /// A debug build stops where the answer still holds its side: the request would go out under no
    /// guard of its own, and the engine would hear a release.
    #[inline]
    pub fn into_guarded_worker(self) -> Arc<dyn Worker> {
        debug_assert!(
            match self.engine.as_deref() {
                Some(Kept::Engine(engine)) => !engine.side.lock().is_unsent(),
                Some(Kept::Send(owed)) => owed.sent.load(Ordering::Relaxed),
                _ => true,
            },
            "a worker is handed on behind its guard"
        );
        self.worker
    }
}

/// What is left of an answer's engine side when its worker's handle goes on ahead of the send
/// ([`Placed::unsent`]): the engine's side of the request and the routing value the engine names.
#[derive(Debug)]
pub struct Unsent(KeptSlot);

impl Unsent {
    /// Whether this prefill owes the engine a send (or carries engine routing metadata): `false`
    /// for an unkeyed drop-only hook kept only to wake `candidate.in_flight` tickets on an unobservable
    /// worker.
    #[inline]
    #[must_use]
    pub fn owes_send(&self) -> bool {
        matches!(self.0.as_deref(), Some(Kept::Engine(_) | Kept::Send(_)))
    }

    /// Load guard on `worker` under `key` ahead of [`Self::sent`]; a paired prefill takes its
    /// booking's `candidate.in_flight` unit so it counts once.
    #[inline]
    pub fn ahead(&mut self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        match self.0.as_deref_mut() {
            Some(Kept::Engine(engine)) => match engine.side.get_mut() {
                SideSlot::Unsent(s) if s.reads_in_flight() || is_unobservable(worker.as_ref()) => {
                    engine.ahead(worker, key)
                }
                slot => match slot.unleased_drop() {
                    Some(t) => attach_in_flight(t, WorkerLoadGuard::with_key(worker, key)),
                    None => WorkerLoadGuard::with_key(worker, key),
                },
            },
            Some(Kept::Drop(t, _)) => attach_in_flight(*t, WorkerLoadGuard::with_key(worker, key)),
            _ => WorkerLoadGuard::with_key(worker, key),
        }
    }

    /// Up to the send the worker counted the request under the route's key; from here on the guard
    /// counts under the engine's routing value, where it names one.
    #[inline(never)]
    pub fn sent(self, guard: WorkerLoadGuard) -> WorkerLoadGuard {
        let Some(kept) = self.0.as_deref() else {
            return guard;
        };
        let guard = match kept.key(None) {
            Some(key) => guard.under_key(key),
            None => guard,
        };
        kept.send(guard, false)
    }
}

struct Moved<'a> {
    worker: Arc<dyn Worker>,
    side: Box<PlacementSide>,
    key: Option<Box<str>>,
    named: &'a Named,
    stated: Stated,
}

impl ByEngine {
    fn key<'a>(&'a self, key: Option<&'a str>) -> Option<&'a str> {
        self.named.key().or(key)
    }

    /// For the primary guard, moves the unsent booking's `candidate.in_flight` unit into `worker.load()`
    /// in one transfer, before `side.sent()` runs any wakeups or eviction callbacks.
    fn guard(
        &self,
        worker: Arc<dyn Worker>,
        key: Option<&str>,
        keeping_end: bool,
    ) -> WorkerLoadGuard {
        let key = self.key(key);
        let taken = {
            let mut slot = self.side.lock();
            if let SideSlot::DropOnly(t) = *slot {
                drop(slot);
                return attach_in_flight(t, WorkerLoadGuard::with_key(worker, key));
            }
            slot.take_for_send()
        };
        match taken {
            Ok((mut side, target)) => {
                let booking = side.in_flight_booking_key();
                let pool = booking
                    .map(|(.., pool)| pool)
                    .or_else(|| target.map(|(.., pool)| pool))
                    .unwrap_or(booked::FIRST_POOL);
                let (guard, _) = match booking
                    .map(|(door, ..)| door)
                    .or_else(|| target.map(|(door, ..)| door))
                {
                    Some(door) => door.pair_primary_guard(
                        booking.map(|(_, key, _)| key),
                        pool,
                        target.map(|(_, wr, ..)| wr),
                        false,
                        || WorkerLoadGuard::with_key(worker, key),
                    ),
                    None => (WorkerLoadGuard::with_key(worker, key), None),
                };
                let primary = target.and_then(|(door, (worker_id, rank), lease, pool)| {
                    InProcess::primary_guard_added(
                        door,
                        worker_id,
                        rank,
                        lease,
                        pool,
                        Some(guard.worker()),
                    )
                });
                side.sent();
                if keeping_end {
                    *self.end.lock() = side.side_end();
                }
                match primary {
                    Some(hold) => {
                        guard.keeping_with_release(Box::new(GuardedSide::new(side, hold)))
                    }
                    None => {
                        if target.is_some() {
                            side.recheck_in_flight_on_drop();
                        }
                        guard.keeping_with_release(side)
                    }
                }
            }
            Err(Some((door, (worker_id, rank), lease, pool))) => {
                let guard = WorkerLoadGuard::with_key(worker, key);
                if let Some(hold) = InProcess::in_flight_guard_added(
                    door,
                    worker_id,
                    rank,
                    lease,
                    pool,
                    Some(guard.worker()),
                ) {
                    guard.keeping_with_release(Box::new(hold))
                } else {
                    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker_id, rank)))
                }
            }
            Err(None) => WorkerLoadGuard::with_key(worker, key),
        }
    }

    /// Moves an unsent booking's `candidate.in_flight` unit into the guard in one transfer, so no
    /// `candidate.in_flight` read counts both.
    fn ahead(&self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        let paired = {
            let slot = self.side.lock();
            if let Some(target) = slot.unleased_drop() {
                drop(slot);
                return attach_in_flight(target, WorkerLoadGuard::with_key(worker, key));
            }
            slot.as_unsent()
                .map(|side| (side.in_flight_booking_key(), side.in_flight_target()))
        };
        let Some((booking, target)) = paired else {
            return WorkerLoadGuard::with_key(worker, key);
        };
        Self::make_ahead_guard(booking, target, || WorkerLoadGuard::with_key(worker, key))
    }

    fn make_ahead_guard(
        booking: Option<(&'static InProcess, booked::Key, u8)>,
        target: Option<InFlightTarget>,
        make_guard: impl FnOnce() -> WorkerLoadGuard,
    ) -> WorkerLoadGuard {
        let door = booking
            .map(|(door, ..)| door)
            .or_else(|| target.map(|(door, ..)| door));
        let pool = booking
            .map(|(.., pool)| pool)
            .or_else(|| target.map(|(.., pool)| pool))
            .unwrap_or(booked::FIRST_POOL);
        let (guard, paired) = match door {
            Some(door) => door.pair_primary_guard(
                booking.map(|(_, key, _)| key),
                pool,
                target.map(|(_, wr, ..)| wr),
                true,
                make_guard,
            ),
            None => (make_guard(), None),
        };
        Self::attach_ahead_guard(guard, paired, target)
    }

    fn move_ahead_guard(
        ahead: WorkerLoadGuard,
        worker: Arc<dyn Worker>,
        booking: Option<(&'static InProcess, booked::Key, u8)>,
        target: Option<InFlightTarget>,
    ) -> WorkerLoadGuard {
        if !ahead.shares_runtime(&worker) {
            return Self::make_ahead_guard(booking, target, || ahead.onto(worker));
        }
        let existing = ahead
            .kept_ref::<AheadGuard<InProcess>>()
            .map(AheadGuard::state);
        let plain_target = target.map(|(door, wr, lease, _)| (door, wr, lease));
        let matching_hold = target.is_some_and(|(door, (worker_id, rank), lease, pool)| {
            let pool_idx = usize::from(pool == booked::DECODE_POOL);
            lease.is_some_and(|id| {
                ahead.has_kept::<GuardHold>(|h| {
                    h.matches_target(door, worker_id, rank, id, pool_idx)
                })
            })
        });
        let reusable_kept = ahead
            .kept_ref::<AheadGuard<InProcess>>()
            .is_some_and(|ag| ag.matches_target(plain_target) && (!ag.has_hold() || matching_hold));
        let door = booking
            .map(|(door, ..)| door)
            .or_else(|| target.map(|(door, ..)| door));
        let pool = booking
            .map(|(.., pool)| pool)
            .or_else(|| target.map(|(.., pool)| pool))
            .unwrap_or(booked::FIRST_POOL);
        let mut old_kept = None;
        let mut stale_ahead = None;
        let transfer = |reuse: bool| {
            let prev = if reuse {
                match ahead.transfer_shared_runtime(Arc::clone(&worker)) {
                    Ok((guard, kept)) => {
                        old_kept = kept;
                        return guard;
                    }
                    Err(prev) => prev,
                }
            } else {
                ahead
            };
            let guard = prev.onto(worker);
            stale_ahead = Some(prev);
            guard
        };
        let (guard, paired) = match door {
            Some(door) => door.transfer_ahead_guard(
                booking.map(|(_, key, _)| key),
                pool,
                target.map(|(_, wr, ..)| wr),
                existing.as_ref(),
                transfer,
            ),
            None => (
                transfer(existing.as_ref().is_none_or(|state| !state.carries_unit())),
                None,
            ),
        };
        let guard = match (old_kept, existing, paired) {
            (Some(kept), Some(prev), Some(state)) if reusable_kept && prev.ptr_eq(&state) => {
                guard.keeping_with_release(kept)
            }
            (Some(kept), None, None) if matching_hold => guard.keeping_with_release(kept),
            (old_kept, _, paired) => {
                let guard = Self::attach_ahead_guard(guard, paired, target);
                drop(old_kept);
                guard
            }
        };
        drop(stale_ahead);
        guard
    }

    fn attach_ahead_guard(
        guard: WorkerLoadGuard,
        paired: Option<AheadState>,
        target: Option<InFlightTarget>,
    ) -> WorkerLoadGuard {
        let hold = target.and_then(|(door, (worker_id, rank), lease, pool)| {
            InProcess::primary_guard_added(door, worker_id, rank, lease, pool, Some(guard.worker()))
        });
        let has_hold = hold.is_some();
        let plain_target = target.map(|(door, wr, lease, _)| (door, wr, lease));
        let guard = match paired {
            Some(state) => {
                guard.keeping_with_release(Box::new(AheadGuard::new(state, plain_target, has_hold)))
            }
            None => match target {
                Some((door, (worker_id, rank), ..)) if !has_hold => {
                    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker_id, rank)))
                }
                _ => guard,
            },
        };
        match hold {
            Some(hold) => guard.keeping_with_release(Box::new(hold)),
            None => guard,
        }
    }

    fn send(&self, guard: WorkerLoadGuard, keeping_end: bool) -> WorkerLoadGuard {
        let taken = {
            let mut slot = self.side.lock();
            if let SideSlot::DropOnly(t) = *slot {
                drop(slot);
                return attach_in_flight(t, guard);
            }
            slot.take_for_send()
        };
        match taken {
            Ok((mut side, target)) => {
                // Record the primary guard ahead of `side.sent()` so flipping `Listed::sent` never
                // exposes `dispatched && live_guards == 0`; skip if `Placed::ahead` already
                // attached a `GuardHold` for this lease and pool.
                let primary = target.and_then(|(door, (worker, rank), lease, pool)| {
                    let pool_idx = usize::from(pool == booked::DECODE_POOL);
                    if lease.is_some_and(|id| {
                        guard.has_kept::<GuardHold>(|h| h.lease() == id && h.pool() == pool_idx)
                    }) {
                        None
                    } else {
                        InProcess::primary_guard_added(
                            door,
                            worker,
                            rank,
                            lease,
                            pool,
                            Some(guard.worker()),
                        )
                    }
                });
                side.sent();
                if keeping_end {
                    *self.end.lock() = side.side_end();
                }
                match primary {
                    Some(hold) => {
                        guard.keeping_with_release(Box::new(GuardedSide::new(side, hold)))
                    }
                    None => {
                        if let Some((door, (worker, rank), ..)) = target {
                            if !guard.has_kept::<InFlightDrop>(|d| d.matches(door, worker, rank))
                                && !guard.has_kept::<AheadGuard<InProcess>>(|a| {
                                    a.matches(door, worker, rank)
                                })
                            {
                                side.recheck_in_flight_on_drop();
                            }
                        }
                        guard.keeping_with_release(side)
                    }
                }
            }
            Err(Some((door, (worker, rank), lease, pool))) => {
                let pool_idx = usize::from(pool == booked::DECODE_POOL);
                let lease = lease.filter(|&id| {
                    !guard.has_kept::<GuardHold>(|h| h.lease() == id && h.pool() == pool_idx)
                });
                if let Some(hold) = InProcess::in_flight_guard_added(
                    door,
                    worker,
                    rank,
                    lease,
                    pool,
                    Some(guard.worker()),
                ) {
                    guard.keeping_with_release(Box::new(hold))
                } else if !guard.has_kept::<InFlightDrop>(|d| d.matches(door, worker, rank))
                    && !guard.has_kept::<AheadGuard<InProcess>>(|a| a.matches(door, worker, rank))
                {
                    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker, rank)))
                } else {
                    guard
                }
            }
            Err(None) => guard,
        }
    }

    #[inline(never)]
    fn ended(&self, status: u16, answered: impl FnOnce() -> bool) {
        let end = std::mem::take(&mut *self.end.lock());
        if !end.is_empty() {
            reported(&end, status, answered());
        }
    }

    #[inline(never)]
    fn decode_again(
        &self,
        ahead: WorkerLoadGuard,
        ask: impl FnOnce(&mut PlacementSide, Stated, &WorkerLoadGuard) -> Option<Arc<dyn Worker>>,
    ) -> (Option<Moved<'_>>, WorkerLoadGuard) {
        let mut held = self.side.lock();
        let Some(side) = held.as_mut() else {
            return (None, ahead);
        };
        // A decode the engine booked with its prefill does not stand chosen; the engine would
        // refuse the call by name, so none is made and the first decode stands.
        if !side.decode_chosen() {
            return (None, ahead);
        }
        // The call's decision reads its first decode without the request under the key `ahead`
        // counts it under, so `counted_under` is said before `ask`.
        side.counted_under(ahead.routing_key());
        let asked = ask(side, self.stated, &ahead);
        let (ahead, key) = Self::keyed(side, asked.as_ref(), ahead);
        self.moved(held, asked, ahead, key)
    }

    /// The guard counts the request under the new key before the count of the key it held is
    /// lowered.
    fn keyed(
        side: &PlacementSide,
        taken: Option<&Arc<dyn Worker>>,
        ahead: WorkerLoadGuard,
    ) -> (WorkerLoadGuard, Option<Box<str>>) {
        match taken.and_then(|_| side.decode_key()) {
            Some(key) => (ahead.under_key(&key), Some(key)),
            None => (ahead, None),
        }
    }

    #[inline(always)]
    fn moved(
        &self,
        mut held: MutexGuard<'_, SideSlot>,
        taken: Option<Arc<dyn Worker>>,
        ahead: WorkerLoadGuard,
        key: Option<Box<str>>,
    ) -> (Option<Moved<'_>>, WorkerLoadGuard) {
        let Some(worker) = taken.filter(|worker| !ahead.counts(worker)) else {
            return (None, ahead);
        };
        let Some(side) = held.take_unsent() else {
            return (None, ahead);
        };
        drop(held);
        let booking = side.in_flight_booking_key();
        let target = side.in_flight_target();
        let guard = Self::move_ahead_guard(ahead, Arc::clone(&worker), booking, target);
        let moved = Moved {
            worker,
            side,
            key,
            named: &self.named,
            stated: self.stated,
        };
        (Some(moved), guard)
    }

    #[cfg(feature = "follower")]
    #[inline(never)]
    fn decode_asked<F>(&self, ask: impl FnOnce(&PlacementSide, Stated) -> F) -> Option<F> {
        let held = self.side.lock();
        let side = held.as_deref().filter(|side| side.decode_chosen())?;
        Some(ask(side, self.stated))
    }

    /// No test of whether the decode stands chosen: behind a first half it stands chosen for
    /// nobody, and the side's own second half reads the call's turn.
    #[cfg(feature = "follower")]
    #[inline(never)]
    fn decode_placed(
        &self,
        ahead: WorkerLoadGuard,
        place: impl FnOnce(&mut PlacementSide, Stated, &WorkerLoadGuard) -> Option<Arc<dyn Worker>>,
    ) -> (Option<Moved<'_>>, WorkerLoadGuard) {
        let mut held = self.side.lock();
        let Some(side) = held.as_mut() else {
            return (None, ahead);
        };
        side.counted_under(ahead.routing_key());
        let taken = place(side, self.stated, &ahead);
        let (ahead, key) = Self::keyed(side, taken.as_ref(), ahead);
        self.moved(held, taken, ahead, key)
    }
}

impl Placed {
    /// The answer's side stays locked while `ask` runs: `ask` must not call back into this answer.
    #[must_use = "the moved answer keeps the decode's side, and the guard counts the request"]
    #[inline]
    pub fn decode_again(
        &self,
        ahead: WorkerLoadGuard,
        ask: impl FnOnce(&mut PlacementSide, Stated, &WorkerLoadGuard) -> Option<Arc<dyn Worker>>,
    ) -> (Option<Self>, WorkerLoadGuard) {
        match self.engine.as_deref().and_then(Kept::engine) {
            None => (None, ahead),
            Some(first) => {
                let (moved, ahead) = first.decode_again(ahead, ask);
                (moved.map(Self::moved_to), ahead)
            }
        }
    }

    /// The side is locked for `ask` alone, not across the host's wait; `ask` must not call back
    /// into this answer. A future dropped unawaited leaves the call's turn taken.
    #[cfg(feature = "follower")]
    #[must_use = "the first half's future is awaited, and the second half takes its answer"]
    #[inline]
    pub fn decode_asked<F>(&self, ask: impl FnOnce(&PlacementSide, Stated) -> F) -> Option<F> {
        self.engine.as_deref()?.engine()?.decode_asked(ask)
    }

    /// The answer's side is locked for the time of `place` alone: `place` must not call back into
    /// this answer.
    #[cfg(feature = "follower")]
    #[must_use = "the moved answer keeps the decode's side, and the guard counts the request"]
    #[inline]
    pub fn decode_placed(
        &self,
        ahead: WorkerLoadGuard,
        place: impl FnOnce(&mut PlacementSide, Stated, &WorkerLoadGuard) -> Option<Arc<dyn Worker>>,
    ) -> (Option<Self>, WorkerLoadGuard) {
        match self.engine.as_deref().and_then(Kept::engine) {
            None => (None, ahead),
            Some(first) => {
                let (moved, ahead) = first.decode_placed(ahead, place);
                (moved.map(Self::moved_to), ahead)
            }
        }
    }

    #[inline(never)]
    fn moved_to(moved: Moved<'_>) -> Self {
        let routing_key = moved.key.as_deref().or_else(|| moved.named.key());
        let mut placed = Self::by_side(moved.worker, moved.side, routing_key, moved.stated);
        if let (Some(issued), Some(Kept::Engine(engine))) =
            (moved.named.issued(), placed.engine.as_deref_mut())
        {
            engine.named.issue(issued.clone());
        }
        placed
    }

    /// Whether this answer keeps a side of the engine's placement that no guard took yet.
    #[cfg(any(test, feature = "test-util"))]
    pub fn keeps_side(&self) -> bool {
        match self.engine.as_deref() {
            Some(Kept::Engine(engine)) => engine.side.lock().is_unsent(),
            Some(Kept::Send(owed)) => !owed.sent.load(Ordering::Relaxed),
            _ => false,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/tracking/placed/tests.rs"]
mod tests;
