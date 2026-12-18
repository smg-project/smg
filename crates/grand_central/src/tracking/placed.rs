//! A placement's answer at a host that decides in its own process, as the
//! request's load guard takes it.
//!
//! A host's placement answers the worker it picked ([`Placed`]), and a
//! pair's two ([`PlacedPair`]). A route makes the request's load guard
//! from the answer, in the place it made one from the worker. Where the
//! engine placed the request, the guard keeps the engine's side of the
//! placement to the request's end. The engine hears the dispatch where the
//! guard is made, and the end where the guard and every handle on that end
//! ([`RequestEnd`]) are gone. An answer of the host's own pick keeps one
//! empty word, and its guard is the plain guard of its worker.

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
    placement::{Encoders, SendOwed},
    rank_credit::RankSend,
    Outcome, Placement, PlacementSide, SideEnd, TransportClass,
};
#[cfg(feature = "follower")]
use crate::engine::WithoutController;
use crate::{
    document::spec::routing_key::ISSUED_BYTES,
    engine::{
        in_process::{GuardHold, InFlightDrop, InProcess},
        view::WorkerId,
        IssuedSession,
    },
};

/// What a route states of its request for the engine alone: the
/// facts no classic policy reads, which the host's own inputs do not hold.
/// A route hands a placement function a call that states them. The function
/// hands the call on unmade to the engine's arm, which stands out of line
/// and makes it, as it reads a pair index again: a classic
/// placement reads none of it, and the call's own reads of the body are
/// not made for one. A route's call takes what it reads by value (`move`),
/// or borrows what its route holds until the placement answers in any
/// case, as a stage holds its request: nothing of the request is kept in
/// memory for the call on the way to a classic placement.
///
/// A pair's decode keeps what its request stated ([`Placed::stated`]): a
/// route that holds the body no more states it again from that answer,
/// where it asks the decode again and where it retries the request.
///
/// Further facts add their fields: a host makes the record by
/// [`Self::of_limit`] or [`Self::nothing`], and adds the request's caller
/// by [`Self::of_caller`] and its body's own size by [`Self::sized`],
/// since no literal of it builds outside this crate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Stated {
    /// The most tokens the request's answer may hold, as its body states
    /// the limit: one answer's, whatever the request's count of samples or
    /// prompts. Zero states none.
    pub max_output_tokens: u32,
    /// The priority that the request's host states for it. Zero states
    /// none: under a spec that states a priority or reads one, the engine
    /// then makes the request's priority itself.
    pub priority: i32,
    /// The fingerprint of the request's tenant, as the host's own check of
    /// the caller resolved it: [`fingerprint`](crate::engine::fingerprint)
    /// of the tenant's id. Zero states none.
    pub tenant: u64,
    /// The size in tokens of the request's body, every prompt of it, as
    /// its host counts it ([`Self::sized`]). Zero states none.
    pub body_tokens: u32,
}

impl Stated {
    /// Nothing stated: for a caller that parsed no body, and for a case.
    #[inline]
    pub fn nothing() -> Self {
        Self::default()
    }

    /// The body's output limit as the host's reader of the body answers
    /// it, and nothing else.
    #[inline]
    pub fn of_limit(limit: Option<u32>) -> Self {
        Self {
            max_output_tokens: limit.unwrap_or(0),
            ..Self::default()
        }
    }

    /// The same record for a request of the tenant whose fingerprint is
    /// `tenant` (zero: of none), for which its host states the priority
    /// band `priority` (zero: it states none). A host whose catalog says
    /// it states a request's tenant
    /// ([`StageRegistry::stating_tenants`](crate::stages::StageRegistry::stating_tenants))
    /// hands the two on with its request
    /// ([`PlaceRequest::tenant_hash`](crate::engine::PlaceRequest::tenant_hash),
    /// [`PlaceRequest::priority`](crate::engine::PlaceRequest::priority)).
    /// The engine reads the number where the request's priority header
    /// states none, under a document that states a priority or reads one.
    #[inline]
    #[must_use]
    pub fn of_caller(mut self, tenant: u64, priority: i32) -> Self {
        self.tenant = tenant;
        self.priority = priority;
        self
    }

    /// The same record under the limit `limit`, where it is one: a route
    /// that reads a request's limit apart from its caller states the two
    /// together. `None` keeps the record's own limit.
    #[inline]
    #[must_use]
    pub fn limited(mut self, limit: Option<u32>) -> Self {
        if let Some(limit) = limit {
            self.max_output_tokens = limit;
        }
        self
    }

    /// The same record for a request whose body its host sizes at `tokens`
    /// tokens, over every prompt of it. The count is the host's own: the
    /// ids its body states, or the host's estimate of its text. Zero
    /// states none.
    ///
    /// A host states the size apart from the prompt it hands on, where
    /// that prompt is less than the body: the first sequence of a batch,
    /// the token ids of a header. The prompt stays what the stages place
    /// by, and the host hands this size on with its request
    /// ([`PlaceRequest::body_tokens`](crate::engine::PlaceRequest::body_tokens)).
    #[inline]
    #[must_use]
    pub fn sized(mut self, tokens: u32) -> Self {
        self.body_tokens = tokens;
        self
    }
}

/// A selected prefill/decode pair as the pair placement answers it
/// (the host's pair placement): each worker as a [`Placed`]. A route holds each
/// side's load in the place it held one before. The prefill's is a plain
/// guard of its worker under the route's key, made where the prefill's
/// load is acquired, ahead of its send: what the prefill's answer owes
/// that send goes with the load ([`Placed::unsent`]) and is said where the
/// prefill goes out ([`Unsent::sent`]). The decode's, which a route makes
/// ahead of the decode's send, is made by [`Placed::ahead`] with
/// [`Placed::sent`] at that send.
///
/// Under the classic policies the two guards are the ones a route made
/// before. Where the engine placed the pair and is owed its events, each
/// guard keeps its own side of the engine's one placement: the engine
/// hears a side's dispatch where that side is sent and its end where that
/// side's guard is dropped, in whichever order the two fall. A pair it is
/// owed nothing of keeps no side, and the engine hears nothing of it.
///
/// A host makes the record by [`Self::of`] or [`Self::by_engine`]: no
/// literal of it builds outside this crate.
#[non_exhaustive]
pub struct PlacedPair {
    pub prefill: Placed,
    pub decode: Placed,
    /// The selected prefill worker's runtime, which under a homogeneous
    /// caller is the runtime both pools run.
    pub runtime: RuntimeType,
}

impl PlacedPair {
    /// A pair of the host's own pick, or one whose two answers the host
    /// holds: the two answers, and the selected prefill worker's runtime.
    #[inline(always)]
    pub fn of(prefill: Placed, decode: Placed, runtime: RuntimeType) -> Self {
        Self {
            prefill,
            decode,
            runtime,
        }
    }

    /// The pair the engine placed: each worker with its own side of
    /// the placement, both counted under the routing value the engine
    /// names. The decode's answer keeps what the request stated for the
    /// engine alone: it is the one asked again. `None` for a placement
    /// that names no decode, which the engine answers no pair's lists with.
    ///
    /// A pair of which the engine is owed nothing keeps no side: its two
    /// workers are taken in place, as a single request's worker is.
    pub fn by_engine(placement: Placement<'_>, stated: Stated) -> Option<Self> {
        // The prefill carries the count for whichever leg goes out first.
        #[cfg(feature = "follower")]
        let owed = placement.without_controller();
        if !placement.owes_events() {
            let Placement {
                worker: prefill,
                decode,
                routing_key,
                ..
            } = placement;
            let runtime = prefill.metadata().spec.runtime_type;
            let prefill = Placed::by_engine(prefill, None, routing_key);
            #[cfg(feature = "follower")]
            let prefill = prefill.counting(owed);
            return Some(Self {
                prefill,
                decode: Placed::stating(decode?, routing_key, stated),
                runtime,
            });
        }
        let routing_key = placement.routing_key;
        let prefill = Arc::clone(&placement.worker);
        let decode = placement.decode.clone()?;
        let runtime = prefill.metadata().spec.runtime_type;
        // Each side goes into its box out of the pair as the engine hands
        // it. Bound by itself first, or asked through `?`, a side is
        // copied whole once more on the way. The placement names a decode
        // worker here, so its sides are asked where a pair's are made.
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
        // A prefill's answer is asked nothing again.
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

/// A handle on one request's end, for whoever reads the request's answer:
/// the reader reports the answer's status through it ([`Self::report`]),
/// and may hold it past the request's load guard.
///
/// A route asks it of the guard ([`Self::of`]) and tests nothing of who
/// placed the request. The handle is empty for a guard that keeps no side
/// of the engine's. A classic guard keeps none. A guard made ahead of
/// its send keeps none until that send hands it the side: [`Placed::ahead`]
/// until [`Placed::sent`], the load of a pair's prefill until
/// [`Unsent::sent`]. A guard made of another keeps none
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
struct GuardedSide {
    side: Box<PlacementSide>,
    hold: GuardHold,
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
        return guarded.side.side_end();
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
fn reported(end: &SideEnd, status: u16, answered: bool) {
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

/// The worker a single-request placement picked, as the placement functions
/// answer it: the request's worker, and what the request's load guard takes
/// from the answer ([`Placed::guard`]).
///
/// It reads as the worker: a route calls the worker's methods on it, and
/// takes the worker's shared handle by [`Placed::worker`]. A route makes the
/// request's load guard from it, in the place it made one from the worker.
///
/// Under the classic policies that guard is the one a route made before,
/// counted under the route's own key. Where the engine placed the
/// request, the guard is counted under the routing
/// value the engine names, and under the route's own key where it names
/// none. It keeps the engine's placement to the request's end: the engine
/// hears the dispatch where the guard is made, and the end where the guard
/// and every handle on that end are gone. It is told the outcome where its
/// route reports it ([`Placed::ended`], [`RequestEnd`]), and otherwise only
/// that the request ended.
///
/// A pair's prefill is the one answer whose guard is made of its worker
/// alone, ahead of its send and under the route's key: what the answer
/// owes that send goes on apart from the worker ([`Placed::unsent`]).
///
/// A classic answer is the worker's handle and one empty word: that word is
/// all a classic placement pays for the engine's side of this type.
#[derive(Debug)]
pub struct Placed {
    worker: Arc<dyn Worker>,
    /// What the request's load guard takes where the engine placed
    /// the request. `None` for a worker a classic policy picked, or no
    /// policy at all. `None` too for an answer of the engine whose guard is
    /// the classic one: the engine names no routing value for the request,
    /// is owed none of its events, and the request stated nothing a retry
    /// reads.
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
fn is_unobservable(worker: &dyn Worker) -> bool {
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
            return SideSlot::Sent(Some((self.send.door(), self.send.target(), None)));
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
            let _ = InProcess::in_flight_guard_added(door, worker, rank, None);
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
        let (guard, _) = door.pair_primary_guard(None, Some((worker_id, rank)), true, || {
            WorkerLoadGuard::with_key(worker, key)
        });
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

/// What an answer keeps beside its worker, in the one box an answer of the
/// engine allocates. Every reader matches on it, so an answer that owes a
/// count alone reads as a classic one wherever it is asked.
#[derive(Debug)]
enum Kept {
    /// The engine's part of the request, with the count it may owe.
    Engine(ByEngine),
    /// Unleased dispatch credit owed on first guard acquisition.
    Send(OwedSend),
    /// The count a placement made in its controller's stead owes, and
    /// nothing else: the answer of a placement that keeps no side and
    /// names no routing value.
    #[cfg(feature = "follower")]
    Count(Owed),
}

impl Kept {
    /// The key a guard of this answer counts under: the routing value the
    /// engine names, and the route's own `key` where it names none.
    fn key<'a>(&'a self, key: Option<&'a str>) -> Option<&'a str> {
        match self {
            Self::Engine(engine) => engine.key(key),
            Self::Send(_) => key,
            #[cfg(feature = "follower")]
            Self::Count(_) => key,
        }
    }

    /// The request went out under `guard`, made under [`Self::key`].
    #[inline(never)]
    fn send(&self, guard: WorkerLoadGuard, keeping_end: bool) -> WorkerLoadGuard {
        match self {
            Self::Engine(engine) => engine.send(guard, keeping_end),
            Self::Send(owed) => owed.send(guard),
            #[cfg(feature = "follower")]
            Self::Count(_) => guard,
        }
    }

    /// The load guard of a request this answer placed, out of line: a
    /// classic placement never comes here. It counts under the key
    /// [`Self::key`] names, and is sent.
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
            #[cfg(feature = "follower")]
            Self::Count(_) => WorkerLoadGuard::with_key(worker, key),
        }
    }

    /// A load guard created ahead of dispatch ([`Placed::ahead`]).
    #[inline(never)]
    fn ahead(&self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        match self {
            Self::Engine(engine) => engine.ahead(worker, key),
            Self::Send(owed) => owed.ahead(worker, key),
            #[cfg(feature = "follower")]
            Self::Count(_) => WorkerLoadGuard::with_key(worker, key),
        }
    }

    /// The count the answer owes.
    fn take_count(&self) -> CountAtSend {
        match self {
            Self::Engine(engine) => engine.owed.take(),
            Self::Send(_) => CountAtSend::default(),
            #[cfg(feature = "follower")]
            Self::Count(owed) => owed.take(),
        }
    }

    /// The engine's part, for a reader that asks nothing of an answer
    /// that owes a count alone.
    fn engine(&self) -> Option<&ByEngine> {
        match self {
            Self::Engine(engine) => Some(engine),
            Self::Send(_) => None,
            #[cfg(feature = "follower")]
            Self::Count(_) => None,
        }
    }
}

/// The count an answer owes where its host placed the request in its
/// controller's stead ([`Placed::counting`]), until a send takes it
/// ([`Placed::take_count`]). An answer that owes none pays one test of the
/// option.
#[cfg(feature = "follower")]
#[derive(Debug, Default)]
struct Owed(Option<Once>);

/// [`Owed`] with no count to make: a host that runs under no controller.
#[cfg(not(feature = "follower"))]
#[derive(Debug, Default)]
struct Owed(());

/// A count owed, and whether a taker took it.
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

    /// The count, for the first taker alone.
    fn take(&self) -> Option<WithoutController> {
        (!self.taken.swap(true, Ordering::Relaxed)).then_some(self.count)
    }
}

impl Owed {
    #[cfg(feature = "follower")]
    fn of(count: WithoutController) -> Self {
        Self(Some(Once::of(count)))
    }

    /// The count, for the first send that asks.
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

/// The count a request owes where its host placed it in its controller's
/// stead, carried to the request's send. The function that hands a leg of
/// the request to its transport calls [`Self::count`] at that line. A path
/// that returns ahead of every send drops the value, and nothing is
/// counted; a send that then fails to connect is counted. Empty for every
/// other request.
#[cfg(feature = "follower")]
#[derive(Debug, Default)]
pub struct CountAtSend(Option<Owing>);

/// [`CountAtSend`] with no count to make: a host that runs under no
/// controller.
#[cfg(not(feature = "follower"))]
#[derive(Debug, Default)]
pub struct CountAtSend(());

/// Who takes an owed count: one leg, or the first of several.
#[cfg(feature = "follower")]
#[derive(Debug)]
enum Owing {
    Alone(WithoutController),
    Shared(Arc<Once>),
}

impl CountAtSend {
    /// A leg of the request is handed to its transport. The only place the
    /// count is made: once per request, by the first leg that calls this.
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

    /// This count, for `legs` legs that go out apart, such as a batch's
    /// sub-requests: the first of them to call [`Self::count`] makes it. An
    /// empty count allocates nothing.
    #[cfg(feature = "follower")]
    pub fn legs(self, legs: usize) -> impl Iterator<Item = Self> + Send {
        let shared = self.0.map(|owing| match owing {
            Owing::Alone(count) => Arc::new(Once::of(count)),
            Owing::Shared(once) => once,
        });
        (0..legs).map(move |_| Self(shared.clone().map(Owing::Shared)))
    }

    /// A share of this count, for a leg that goes out beside the legs this
    /// value goes on to: the first of them to call [`Self::count`] makes it.
    #[must_use]
    pub fn share(&mut self) -> Self {
        let mut shares = std::mem::take(self).legs(2);
        *self = shares.next().unwrap_or_default();
        shares.next().unwrap_or_default()
    }

    /// [`Self::legs`] of an empty count.
    #[cfg(not(feature = "follower"))]
    #[expect(clippy::unused_self, reason = "the same call as under `follower`")]
    pub fn legs(self, legs: usize) -> impl Iterator<Item = Self> + Send {
        (0..legs).map(|_| Self::default())
    }
}

/// Target retained after the first guard takes a single placement's side, so
/// additional guards on the same [`Placed`] (such as sub-requests 2..N of a
/// gRPC batch) notify `sent.in_flight` admission limits immediately.
type InFlightTarget = (&'static InProcess, (WorkerId, u16), Option<u64>);

/// The engine's side of a placement before its first guard sends it, then
/// the in-process target retained for extra guards of the same placement.
enum SideSlot {
    Unsent(Box<PlacementSide>),
    Sent(Option<InFlightTarget>),
}

impl fmt::Debug for SideSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsent(side) => f.debug_tuple("Unsent").field(side).finish(),
            Self::Sent(target) => f
                .debug_tuple("Sent")
                .field(&target.map(|(_, rank, _)| rank))
                .finish(),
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

    fn as_unsent(&self) -> Option<&PlacementSide> {
        match self {
            Self::Unsent(side) => Some(side),
            Self::Sent(_) => None,
        }
    }

    #[cfg(feature = "follower")]
    fn as_deref(&self) -> Option<&PlacementSide> {
        self.as_unsent()
    }

    fn as_mut(&mut self) -> Option<&mut Box<PlacementSide>> {
        match self {
            Self::Unsent(side) => Some(side),
            Self::Sent(_) => None,
        }
    }

    fn take_unsent(&mut self) -> Option<Box<PlacementSide>> {
        if self.is_unsent() {
            match std::mem::replace(self, Self::Sent(None)) {
                Self::Unsent(side) => Some(side),
                Self::Sent(_) => None,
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
        }
    }
}

/// What a load guard takes from an answer of the engine.
#[derive(Debug)]
struct ByEngine {
    /// The engine's side of the request, where the engine is owed the
    /// request's events, until the request's load guard takes it. One that
    /// no guard took tells the engine a release where the answer is
    /// dropped.
    side: Mutex<SideSlot>,
    /// A handle on that side's end, kept from the send where the route
    /// made its guard by [`Placed::guard_keeping_end`]: the answer reports
    /// the request's outcome through it ([`Placed::ended`]) and lets it go
    /// there. Empty before that send, behind the report, and for a route
    /// that reports nothing through its answer.
    end: Mutex<SideEnd>,
    /// The routing value the engine names for the request, which the guard
    /// counts it under ([`Named::key`]). None where the engine names none:
    /// a value it keeps as a fingerprint alone, a document that reads no
    /// value. The guard then counts under its route's key. The session id
    /// the request was issued stands here too, where its host said one
    /// ([`Placed::issuing`]).
    named: Named,
    /// What the request stated for the engine alone at the decision that
    /// made this answer, kept by the answer of a pair's decode. Asked again
    /// behind its prefill, that decode states it again from here: its
    /// route may hold the body no more by then. A retry of such a route
    /// reads it too ([`Placed::stated`]), so the decode a request moved to
    /// keeps what the first one kept.
    stated: Stated,
    /// The count owed where the host placed the request in its
    /// controller's stead ([`Placed::counting`]), until its send takes it.
    owed: Owed,
}

/// The session id an answer's request was issued, and the header the id
/// goes back under ([`Placed::issuing`]).
#[derive(Clone, Debug)]
struct IssuedId {
    id: [u8; ISSUED_BYTES],
    under: Box<str>,
}

/// The routing value the engine names for a request, as its answer keeps
/// it, and the session id the request was issued where its host said one.
///
/// Two forms, in the room the value's text alone took: an answer that was
/// issued no id is as large as it was. The text stands in place, empty
/// where the engine names no value. A rare answer keeps its own in a box:
/// one that was issued an id, and one whose value is the empty text,
/// which no engine names.
#[derive(Debug)]
enum Named {
    /// The value's text, empty where the engine names none.
    Key(Box<str>),
    /// An answer that was issued an id, or whose value is the empty text.
    Rare(Box<Rare>),
}

/// What a rare answer keeps ([`Named::Rare`]): its routing value, and the
/// id its request was issued.
#[derive(Debug)]
struct Rare {
    key: Option<Box<str>>,
    issued: Option<IssuedId>,
}

impl Named {
    /// The form of `key`, the routing value the engine names.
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

    /// The routing value the engine names: `None` where it names none.
    #[inline]
    fn key(&self) -> Option<&str> {
        match self {
            Self::Key(key) => (!key.is_empty()).then_some(&**key),
            Self::Rare(rare) => rare.key.as_deref(),
        }
    }

    /// The id the answer's request was issued, where its host said one.
    fn issued(&self) -> Option<&IssuedId> {
        match self {
            Self::Key(_) => None,
            Self::Rare(rare) => rare.issued.as_ref(),
        }
    }

    /// Keeps `issued` beside the routing value, which stands as it stood.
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
    /// A worker picked by a classic policy, or with no policy at all.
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

    /// Converts a single-worker placement into a [`Placed`] answer, returning
    /// any paired placement intact for [`PlacedPair::by_engine`].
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

/// A worker a case holds by its own type, as [`Placed`] answers a worker
/// picked with no policy at all.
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

    /// The answer for a request the engine placed: its worker, the
    /// engine's side of the request where the engine is owed the request's
    /// events, and the routing value, copied out of the request's own
    /// text. An answer that keeps neither is the answer of a classic pick.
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

    /// Out-of-line allocating body of [`Self::by_engine`] so plain answers pay no call
    /// (25 instructions a decision in Callgrind).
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
                // A single worker's answer is asked nothing again.
                stated: Stated::nothing(),
                owed: Owed::default(),
            })),
        }
    }

    /// The answer for the decode of a pair the engine placed and is
    /// owed nothing of: the worker, the routing value the engine names for
    /// the pair and what the request stated for the engine alone, which a
    /// retry of its route reads ([`Placed::stated`]). An answer that keeps
    /// neither is the answer of a classic pick.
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

    /// The answer for one worker of a pair the engine placed: the
    /// worker with its own side of the pair's placement, counted under the
    /// routing value the engine names for the pair. `stated` is what the
    /// request stated for the engine alone at that decision. The side comes
    /// in the box the answer keeps it in: a decode that moved hands on the
    /// box its first answer held.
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

    /// This answer, owing the count of a placement its host made in its
    /// controller's stead ([`Placement::without_controller`]): its
    /// request's send makes it ([`Self::take_count`]). An answer dropped
    /// unsent counts nothing. `None` leaves the answer as it stands.
    #[cfg(feature = "follower")]
    #[inline]
    #[must_use]
    pub fn counting(self, owed: Option<WithoutController>) -> Self {
        match owed {
            None => self,
            Some(owed) => self.counting_owed(owed),
        }
    }

    /// Cold out-of-line body of [`Self::counting`] when a controller count is owed, keeping the
    /// common `None` check inline (15 instructions a decision in Callgrind).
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

    /// The count this answer owes, for the line that hands its request to
    /// the transport ([`CountAtSend::count`]). The first call takes it; a
    /// later one finds it empty.
    #[inline]
    pub fn take_count(&self) -> CountAtSend {
        match self.engine.as_deref() {
            Some(kept) => kept.take_count(),
            None => CountAtSend::default(),
        }
    }

    /// The placed worker's shared handle: the one call that hands it. A
    /// load guard made from the handle keeps no placement: the request's
    /// guard is made by [`Self::guard`].
    #[inline]
    pub fn worker(&self) -> &Arc<dyn Worker> {
        &self.worker
    }

    /// What the request stated for the engine alone ([`Stated`]) at
    /// the decision that made this answer, where the answer is a pair's
    /// decode the engine placed, or the decode such a request moved to.
    /// Nothing for any other answer. A route whose retry holds the body no
    /// more makes this call where the engine decides, off the answer of
    /// the attempt before: a classic retry never makes it.
    #[inline]
    pub fn stated(&self) -> Stated {
        match self.engine.as_deref() {
            Some(Kept::Engine(engine)) => engine.stated,
            _ => Stated::nothing(),
        }
    }

    /// This answer, with the session id its request was issued: for a
    /// host that lent the request `issued` at the call that made the
    /// answer
    /// ([`PlaceRequest::issued_session`](crate::engine::PlaceRequest::issued_session)).
    /// The answer keeps the id that call was answered and the header the
    /// id goes back under, which the call's own ask named
    /// ([`IssuedSession`]). The host reads both where it writes its
    /// response ([`Self::issued_session`],
    /// [`Self::issued_session_header`]). A value that was asked no id
    /// leaves the answer as it stands: the request brought a key, its
    /// binding issues none, or it bears no own id.
    ///
    /// For a pair a host says it on the decode's answer, the one it keeps
    /// to its response. An answer that a decode moved to
    /// ([`Self::decode_again`]) says the id of the answer it moved from.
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
        // A classic answer, or one that owes a count or send alone, takes the
        // engine's part for the id, with what it owed.
        let (slot, owed) = match self.engine.0.take().map(|kept| *kept) {
            Some(Kept::Send(send)) => (send.into_slot(Arc::clone(&self.worker)), Owed::default()),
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

    /// The session id this answer's request was issued, as its host said
    /// it ([`Self::issuing`]): thirty-two lowercase hex digits. `None` for
    /// an answer whose host said none.
    #[must_use]
    pub fn issued_session(&self) -> Option<&str> {
        let issued = self.engine.as_deref()?.engine()?.named.issued()?;
        std::str::from_utf8(&issued.id).ok()
    }

    /// The header the issued id goes back under: the one the request's
    /// binding reads the id from, as the call that issued it named the
    /// header. `None` where [`Self::issued_session`] is.
    #[must_use]
    pub fn issued_session_header(&self) -> Option<&str> {
        let issued = self.engine.as_deref()?.engine()?.named.issued()?;
        Some(&issued.under)
    }

    /// The request's load guard on the placed worker: it raises the worker's
    /// load now and lowers it where it is dropped.
    ///
    /// `key` is the route's own key for the request, which a classic
    /// policy's answer is counted under. An answer of the engine is
    /// counted under the routing value the engine names, and under `key`
    /// where the engine names none: the count a classic policy that names
    /// no key leaves on the worker. The first guard made from an engine's
    /// answer takes the engine's side of the request and tells the engine
    /// the dispatch. For a single request placed in process, later guards on
    /// the same answer also notify `sent.in_flight` admission limits while
    /// transferring the dispatch and booking once.
    #[inline]
    pub fn guard(&self, key: Option<&str>) -> WorkerLoadGuard {
        let worker = Arc::clone(&self.worker);
        match &*self.engine {
            None => WorkerLoadGuard::with_key(worker, key),
            Some(kept) => kept.guard(worker, key, false),
        }
    }

    /// [`Self::guard`] for a route that tells the request's outcome through
    /// this answer ([`Self::ended`]): the answer keeps a handle on the
    /// request's end from this send to its report. A classic answer keeps
    /// nothing, and its guard is [`Self::guard`]'s.
    ///
    /// The end of a request waits for every handle on it. So an answer that
    /// keeps one and outlives its guard holds that end back until it
    /// reports or is dropped: a route that reports nothing through its
    /// answer makes its guard by [`Self::guard`].
    #[inline]
    pub fn guard_keeping_end(&self, key: Option<&str>) -> WorkerLoadGuard {
        let worker = Arc::clone(&self.worker);
        match &*self.engine {
            None => WorkerLoadGuard::with_key(worker, key),
            Some(kept) => kept.guard(worker, key, true),
        }
    }

    /// [`Self::guard`] for a caller that keeps nothing else of the answer:
    /// the worker's handle moves into the guard. A bench's routes and
    /// tests call it. A route keeps its answer and calls [`Self::guard`]
    /// or [`Self::guard_keeping_end`].
    #[cfg(any(test, feature = "test-util"))]
    #[inline]
    pub fn into_guard(self, key: Option<&str>) -> WorkerLoadGuard {
        match &*self.engine {
            None => WorkerLoadGuard::with_key(self.worker, key),
            Some(kept) => kept.guard(self.worker, key, false),
        }
    }

    /// This answer's load guard, made ahead of its send: the worker is
    /// counted from now, under the key [`Self::guard`] counts under, and
    /// the engine hears nothing of the guard. For a pair's decode, whose
    /// guard a route makes at the selection and whose request goes out
    /// behind its prefill. [`Self::sent`] says the send.
    ///
    /// The engine's counts of sends hold a decode issued with its prefill
    /// from that issue. A guard dropped unsent says nothing: the answer's
    /// own drop lets its side go, which the engine hears as a release. Its
    /// counts of sends keep such a decode until its worker's next report
    /// or the count's time limit.
    #[inline]
    pub fn ahead(&self, key: Option<&str>) -> WorkerLoadGuard {
        let worker = Arc::clone(&self.worker);
        match &*self.engine {
            None => WorkerLoadGuard::with_key(worker, key),
            Some(kept) => kept.ahead(worker, key),
        }
    }

    /// The request went out under `ahead`, a guard [`Self::ahead`] made:
    /// the engine hears the dispatch now, and the guard keeps the
    /// placement's side, so the guard's drop is the side's end.
    /// [`Self::guard`] is `sent(ahead(key))`. A debug build stops where
    /// `ahead` counts another worker than this answer's.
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

    /// Whether a dispatch that sends this answer, a pair's decode, behind
    /// its prefill owes it anything there: the ask ([`Self::decode_again`]), and
    /// its send said apart from its guard ([`Self::ahead`], [`Self::sent`]).
    /// True where the answer keeps anything of the engine's: a side, a
    /// routing value, or what the request stated. A classic answer is
    /// owed neither, and neither is the answer of a pair the engine is
    /// owed nothing of that keeps none of the three: asked again it
    /// stands, and [`Self::guard`] makes its guard whole. An answer that
    /// keeps no side is asked nothing by its ask: its first decode
    /// stands. A route asks this where it decides its dispatch's
    /// shape: it builds no ask for a decode that is owed nothing, and
    /// sends it as it does with no engine.
    #[inline]
    pub fn owed_behind_prefill(&self) -> bool {
        match self.engine.as_deref() {
            Some(Kept::Engine(_) | Kept::Send(_)) => true,
            #[cfg(feature = "follower")]
            Some(Kept::Count(_)) => false,
            None => false,
        }
    }

    /// The handle on the end of the request this answer placed, for a
    /// route whose guard lies under what rides with it. `ask` finds the
    /// guard made from this answer and asks it ([`RequestEnd::of`]), and is
    /// called only where the engine placed the request. A classic
    /// answer tests its one word and hands the empty handle: nothing is
    /// walked for it.
    #[inline]
    pub fn end_of(&self, ask: impl FnOnce() -> RequestEnd) -> RequestEnd {
        match self.engine.as_deref() {
            Some(Kept::Engine(_)) => ask(),
            Some(Kept::Send(_)) => RequestEnd::default(),
            #[cfg(feature = "follower")]
            Some(Kept::Count(_)) => RequestEnd::default(),
            None => RequestEnd::default(),
        }
    }

    /// Whether the request this answer placed tells the engine its
    /// end: the one word [`Self::end_of`] tests. A route asks it where the
    /// guard is not at hand, or where it would make something for the
    /// report alone. A classic answer says no, and nothing is made for it.
    #[inline]
    pub fn tells_end(&self) -> bool {
        match self.engine.as_deref() {
            Some(Kept::Engine(_) | Kept::Send(_)) => true,
            #[cfg(feature = "follower")]
            Some(Kept::Count(_)) => false,
            None => false,
        }
    }

    /// The request this answer placed ended with `status`, as the route
    /// that keeps the answer takes it at its attempt's account. `answered`
    /// says whether the worker itself answered ([`RequestEnd::report`]):
    /// it is asked only where the engine hears the outcome. A
    /// classic answer pays the test of its one empty word.
    ///
    /// It needs the guard made by [`Self::guard_keeping_end`]: behind any
    /// other guard the answer keeps no handle, and this says nothing.
    #[inline]
    pub fn ended(&self, status: u16, answered: impl FnOnce() -> bool) {
        if let Some(Kept::Engine(engine)) = self.engine.as_deref() {
            engine.ended(status, answered);
        }
    }

    /// This answer's worker, and what the answer still owes its send
    /// ([`Unsent`]): for a pair's prefill, whose load is made ahead of its
    /// send as a plain guard under the route's key, and whose handle goes
    /// on behind that load, with the count the answer owes. A classic
    /// answer owes nothing.
    #[inline]
    pub fn unsent(self) -> (Arc<dyn Worker>, Option<Unsent>, CountAtSend) {
        let Some(kept) = self.engine.as_deref() else {
            return (self.worker, None, CountAtSend::default());
        };
        let count = kept.take_count();
        match kept {
            Kept::Engine(_) | Kept::Send(_) => (self.worker, Some(Unsent(self.engine)), count),
            #[cfg(feature = "follower")]
            Kept::Count(_) => (self.worker, None, count),
        }
    }

    /// The worker alone, for a caller that sends it no request: a bench's
    /// placement, a test. An engine's side of the request is let go here,
    /// which the engine hears as a release. A route never calls this: it
    /// makes its guard by [`Self::guard`].
    #[cfg(any(test, feature = "test-util"))]
    #[inline]
    pub fn into_worker(self) -> Arc<dyn Worker> {
        self.worker
    }

    /// The worker of an answer whose load guard was made: the engine's
    /// side of the request is the guard's by now, so the answer has nothing
    /// left to give up, and the worker's handle moves on with no count. For
    /// a route that hands a pair's decode on behind its guard. A debug
    /// build stops where the answer still holds its side: the request
    /// would go out under no guard of its own, and the engine would hear a
    /// release.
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

/// What is left of an answer's engine side when its worker's handle goes on
/// ahead of the send ([`Placed::unsent`]): the engine's side of the request
/// and the routing value the engine names. [`Self::sent`] says the send.
/// Dropped unsent, it lets the side go, which the engine hears as a
/// release.
#[derive(Debug)]
pub struct Unsent(KeptSlot);

impl Unsent {
    /// The request went out under `guard`, a plain guard of the answer's
    /// worker, made ahead of the send under its route's own key. The engine
    /// hears the dispatch now, and the guard keeps the side, so the guard's
    /// drop is the side's end. From here on the guard counts under the
    /// routing value the engine names, where the engine names one: up to
    /// the send the worker counted the request under the route's key. Out
    /// of line: a classic answer leaves nothing unsent.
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

/// What a pair's decode moved to ([`ByEngine::moved`]): the worker the
/// call took and the side the first answer held, with what that answer
/// named and stated.
struct Moved<'a> {
    worker: Arc<dyn Worker>,
    side: Box<PlacementSide>,
    /// The routing key the call read where the pair's first decision read
    /// another.
    key: Option<Box<str>>,
    named: &'a Named,
    stated: Stated,
}

impl ByEngine {
    /// The key a guard of this answer counts under: the routing value the
    /// engine names, and the route's own `key` where it names none.
    fn key<'a>(&'a self, key: Option<&'a str>) -> Option<&'a str> {
        self.named.key().or(key)
    }

    /// Acquires a load guard and immediately sends it: for the primary guard,
    /// moves its unsent booking's `sent.in_flight` unit into `worker.load()` in
    /// one transfer that no read sees half of, before `side.sent()` runs any
    /// wakeups or eviction callbacks; `Booking::sent()` then moves nothing.
    fn guard(
        &self,
        worker: Arc<dyn Worker>,
        key: Option<&str>,
        keeping_end: bool,
    ) -> WorkerLoadGuard {
        let key = self.key(key);
        let taken = self.side.lock().take_for_send();
        match taken {
            Ok((mut side, target)) => {
                let booking = side.in_flight_booking_key();
                let (guard, _) = match booking
                    .map(|(door, _)| door)
                    .or_else(|| target.map(|(door, ..)| door))
                {
                    Some(door) => door.pair_primary_guard(
                        booking.map(|(_, key)| key),
                        target.map(|(_, wr, _)| wr),
                        false,
                        || WorkerLoadGuard::with_key(worker, key),
                    ),
                    None => (WorkerLoadGuard::with_key(worker, key), None),
                };
                let primary = target.and_then(|(door, (worker_id, rank), lease)| {
                    InProcess::primary_guard_added(door, worker_id, rank, lease)
                });
                side.sent();
                if keeping_end {
                    *self.end.lock() = side.side_end();
                }
                match primary {
                    Some(hold) => guard.keeping_with_release(Box::new(GuardedSide { side, hold })),
                    None => {
                        if target.is_some() {
                            side.recheck_in_flight_on_drop();
                        }
                        guard.keeping_with_release(side)
                    }
                }
            }
            Err(Some((door, (worker_id, rank), lease))) => {
                let guard = WorkerLoadGuard::with_key(worker, key);
                if let Some(hold) = InProcess::in_flight_guard_added(door, worker_id, rank, lease) {
                    guard.keeping_with_release(Box::new(hold))
                } else {
                    guard.keeping_with_release(Box::new(InFlightDrop::new(door, worker_id, rank)))
                }
            }
            Err(None) => WorkerLoadGuard::with_key(worker, key),
        }
    }

    /// Creates a load guard ahead of dispatch. For an unsent single placement
    /// under `sent.in_flight`, moves its booking's unsent unit into the guard
    /// in one transfer, so no `sent.in_flight` read counts both. An unbooked
    /// placement's guard is judged on its worker's members at once, and its
    /// later send adds no `sent.in_flight` twice.
    fn ahead(&self, worker: Arc<dyn Worker>, key: Option<&str>) -> WorkerLoadGuard {
        let key = self.key(key);
        let paired = {
            let slot = self.side.lock();
            slot.as_unsent()
                .map(|side| (side.in_flight_booking_key(), side.in_flight_target()))
        };
        let Some((booking, target)) = paired else {
            return WorkerLoadGuard::with_key(worker, key);
        };
        let door = booking
            .map(|(door, _)| door)
            .or_else(|| target.map(|(door, ..)| door));
        let (guard, paired) = match door {
            Some(door) => door.pair_primary_guard(
                booking.map(|(_, key)| key),
                target.map(|(_, wr, _)| wr),
                true,
                || WorkerLoadGuard::with_key(worker, key),
            ),
            None => (WorkerLoadGuard::with_key(worker, key), None),
        };
        let hold = target.and_then(|(door, (worker_id, rank), lease)| {
            InProcess::primary_guard_added(door, worker_id, rank, lease)
        });
        let has_hold = hold.is_some();
        let guard = match paired {
            Some(state) => {
                guard.keeping_with_release(Box::new(AheadGuard::new(state, target, has_hold)))
            }
            None => match target {
                Some((door, (worker_id, rank), _)) if !has_hold => {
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

    /// The first guard sent takes the engine's side of the request and tells
    /// the engine the dispatch. Later guards on an in-process single answer
    /// notify `sent.in_flight` admission limits without repeating the dispatch
    /// or booking transfer. With `keeping_end` the answer keeps a handle on
    /// that side's end, for its own report.
    fn send(&self, guard: WorkerLoadGuard, keeping_end: bool) -> WorkerLoadGuard {
        let taken = self.side.lock().take_for_send();
        match taken {
            Ok((mut side, target)) => {
                // Record the primary guard ahead of `side.sent()` so flipping
                // `Listed::sent` never exposes `dispatched && live_guards == 0`.
                // Skip if `Placed::ahead` already attached a `GuardHold` for
                // this lease.
                let primary = target.and_then(|(door, (worker, rank), lease)| {
                    if lease.is_some_and(|id| guard.has_kept::<GuardHold>(|h| h.lease() == id)) {
                        None
                    } else {
                        InProcess::primary_guard_added(door, worker, rank, lease)
                    }
                });
                side.sent();
                if keeping_end {
                    *self.end.lock() = side.side_end();
                }
                match primary {
                    Some(hold) => guard.keeping_with_release(Box::new(GuardedSide { side, hold })),
                    None => {
                        if let Some((door, (worker, rank), _)) = target {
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
            Err(Some((door, (worker, rank), lease))) => {
                let lease = lease.filter(|&id| !guard.has_kept::<GuardHold>(|h| h.lease() == id));
                if let Some(hold) = InProcess::in_flight_guard_added(door, worker, rank, lease) {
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

    /// [`Placed::ended`] for a request the engine placed, out of
    /// line: a classic placement never comes here. The handle leaves the
    /// answer with the report, so an answer that outlives its request
    /// holds no end back. A side that never went out has no handle: it
    /// ends as a release. The status is classed behind the handle's test.
    #[inline(never)]
    fn ended(&self, status: u16, answered: impl FnOnce() -> bool) {
        let end = std::mem::take(&mut *self.end.lock());
        if !end.is_empty() {
            reported(&end, status, answered());
        }
    }

    /// A pair's decode asked again for a decode the engine placed, out of
    /// line: an answer of the host's own pick never comes here. The decode
    /// is decided again on this answer's side of the pair, which is held
    /// for the time of that decision: `ask` is handed the side, what the
    /// request stated at the first decision and `ahead`, and answers the
    /// worker the engine names now. A side that a guard took already was
    /// sent: it is asked nothing. Nor is a side whose decode does not
    /// stand chosen ([`PlacementSide::decode_chosen`]): the engine booked
    /// that decode with its prefill, under a document that asks no decode
    /// again or behind a hold of the request, and would refuse the call by
    /// name.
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
        // A decode the engine booked with its prefill does not stand
        // chosen: the document asks no decode again, or a hold of the
        // request booked the pair whole. The engine would refuse the call
        // by name, so none is made: the first decode stands.
        if !side.decode_chosen() {
            return (None, ahead);
        }
        // The call's decision reads its first decode without the request
        // under the key `ahead` counts it under: the engine's where the
        // first decision named one, and the route's own where it named
        // none ([`Self::key`]).
        side.counted_under(ahead.routing_key());
        let asked = ask(side, self.stated, &ahead);
        let (ahead, key) = Self::keyed(side, asked.as_ref(), ahead);
        self.moved(held, asked, ahead, key)
    }

    /// `ahead` behind a decode call of `side` that took `taken`, counted
    /// under the routing key that call read where the pair's first
    /// decision read another ([`PlacementSide::decode_key`]), and that
    /// key. The request is one of that key's from here, where its decode
    /// stands and where it moves: the guard counts it under that key
    /// before the count of the key it held is lowered. A call that took no
    /// decode, or read the first decision's key, leaves `ahead` as it came.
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

    /// Where a decode call took `taken`: what the request moves to, which
    /// takes this answer's side, and `ahead` moved onto that worker.
    /// The first decode stands, with `ahead` as it came, where the call
    /// took no worker and where it took the one `ahead` counts. `key` is
    /// the routing key the call read where the pair's first decision read
    /// another, which `ahead` counts under by now: the answer the request
    /// moves to names it, in the place of this answer's.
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
        let guard = ahead.onto(Arc::clone(&worker));
        let moved = Moved {
            worker,
            side,
            key,
            named: &self.named,
            stated: self.stated,
        };
        (Some(moved), guard)
    }

    /// The first half of a decode asked of a controller, out of line as
    /// [`Self::decode_again`] is. The side is held while `ask` makes the
    /// call's frame, and what `ask` answers leaves with the lock let go.
    /// A side that a guard took already was sent, and a decode that does
    /// not stand chosen is owed no call: `ask` is handed neither.
    #[cfg(feature = "follower")]
    #[inline(never)]
    fn decode_asked<F>(&self, ask: impl FnOnce(&PlacementSide, Stated) -> F) -> Option<F> {
        let held = self.side.lock();
        let side = held.as_deref().filter(|side| side.decode_chosen())?;
        Some(ask(side, self.stated))
    }

    /// The second half, out of line: [`Self::decode_again`] with no test
    /// of whether the decode stands chosen. Behind a first half it stands
    /// chosen for nobody, and the side's own second half reads the call's
    /// turn.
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
        // As the engine's own call is told ([`Self::decode_again`]).
        side.counted_under(ahead.routing_key());
        let taken = place(side, self.stated, &ahead);
        let (ahead, key) = Self::keyed(side, taken.as_ref(), ahead);
        self.moved(held, taken, ahead, key)
    }
}

impl Placed {
    /// A pair's decode asked again behind its prefill's answer, where this
    /// answer is that decode. `ahead` is its load guard, made ahead of its
    /// send ([`Self::ahead`]). `ask` asks the engine on the answer's side
    /// of the pair, and is called only for a decode the engine placed
    /// that stands chosen and was not sent. It answers the worker the
    /// engine names now, and `None` where the first decode stands.
    ///
    /// Answers the decode the request moved to, with `ahead` moved onto
    /// that worker. Where the first decode stands, the answer is none and
    /// `ahead` as it came: an answer of the host's own pick pays the test
    /// of its one empty word.
    ///
    /// The call's decision reads its first decode's count of the key it
    /// reads without the request, where `ahead` counts the request under
    /// that very key ([`WorkerLoadGuard::routing_key`]). The engine's key
    /// is one such, and so is the route's own, which `ahead` counts under
    /// where the first decision named none ([`Self::ahead`]). Under any
    /// other key of `ahead`, or none, the count is read whole.
    ///
    /// A call that took a decode under another routing key than the pair's
    /// first decision read hands the guard back counted under that key,
    /// where the decode stands and where it moved: its request takes
    /// another binding, or a spec came in force between the two calls
    /// ([`Placement::decode_again_keyed`]). The key's count is raised
    /// before the count of the key the guard held is lowered
    /// ([`WorkerLoadGuard::under_key`]), and the answer the request moved
    /// to names that key. A call that names no key in the clear leaves the
    /// guard under the key it holds.
    ///
    /// The answer's side stays locked while `ask` runs: `ask` must not call
    /// back into this answer.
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

    /// The first half of [`Self::decode_again`] for a host that runs under
    /// a controller, where this answer is the pair's decode:
    /// [`Self::decode_placed`] is the second, and the host waits between
    /// the two. `ask` is handed the answer's side of the pair and what the
    /// request stated at the first decision. It states the request again
    /// and answers the future of the side's first half
    /// ([`PlacementSide::decode_asked`]), which holds no lock and borrows
    /// nothing of the side.
    ///
    /// Answers what `ask` answered. `None`, with `ask` not called, where no
    /// call is owed: an answer of the host's own pick, which pays the test
    /// of its one empty word; a side a guard took, which was sent; and a
    /// decode that does not stand chosen, which the engine booked with its
    /// prefill. The first decode then stands, and no second half is made.
    ///
    /// The answer's side is locked for the time of `ask` alone: no lock of
    /// the answer crosses the host's wait. `ask` must not call back into
    /// this answer.
    ///
    /// A future dropped unawaited leaves the call's turn taken: the decode
    /// stands chosen for nobody, and its send then says nothing of it.
    #[cfg(feature = "follower")]
    #[must_use = "the first half's future is awaited, and the second half takes its answer"]
    #[inline]
    pub fn decode_asked<F>(&self, ask: impl FnOnce(&PlacementSide, Stated) -> F) -> Option<F> {
        self.engine.as_deref()?.engine()?.decode_asked(ask)
    }

    /// The second half of [`Self::decode_again`] for a host that runs
    /// under a controller: called once, behind the future of the first
    /// ([`Self::decode_asked`]). `place` is handed the answer's side, what
    /// the request stated at the first decision and `ahead`. It states the
    /// request again, over its lists as they stand now, places the decode
    /// by the answer the host waited for
    /// ([`PlacementSide::decode_placed`]), and answers the worker that
    /// half took, or `None` where it took none.
    ///
    /// Answers as [`Self::decode_again`] does: the decode the request
    /// moved to, with `ahead` moved onto that worker; or none and `ahead`
    /// as it came where the first decode stands, which is where the half
    /// took no worker and where it took the one `ahead` counts. Where the
    /// host's own engine took the decode under another routing key than
    /// the pair's first decision read, the guard counts under that key, as
    /// behind that call. A controller's answer names no key. Whether
    /// the decode stands chosen is not asked here: behind a first half it
    /// stands chosen for nobody, and the side's own second half reads the
    /// call's turn.
    ///
    /// `place` is not called for a side a guard took across the wait,
    /// whose send ended the call, nor for an answer of the host's own
    /// pick. The asked answer then falls with `place`, and what it issued
    /// is released by name.
    ///
    /// The answer's side is locked for the time of `place` alone. `place`
    /// must not call back into this answer.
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

    /// The answer a pair's decode moved to ([`ByEngine::moved`]): it keeps
    /// the side the first answer held, under the routing key the call read
    /// where it read another, and the first answer's where it did not.
    #[inline(never)]
    fn moved_to(moved: Moved<'_>) -> Self {
        // The decode the request moved to is asked nothing again: the
        // engine decides a pair's decode again once. Its answer keeps what
        // the request stated all the same, for a retry that states it
        // again off the answer of the attempt before ([`Placed::stated`]).
        let routing_key = moved.key.as_deref().or_else(|| moved.named.key());
        let mut placed = Self::by_side(moved.worker, moved.side, routing_key, moved.stated);
        // The id the request was issued moves with it: its host hands the
        // id on from the answer it holds at its response.
        if let (Some(issued), Some(Kept::Engine(engine))) =
            (moved.named.issued(), placed.engine.as_deref_mut())
        {
            engine.named.issue(issued.clone());
        }
        placed
    }

    /// Whether this answer keeps a side of the engine's placement that no
    /// guard took yet. For a case: a route reads nothing of it.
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
