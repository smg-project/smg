//! The records a link keeps behind its locks: the session pins a link lists
//! ([`Pins`], [`Pinned`]), the registration key of each worker a page can
//! name ([`Keys`]), a request's id as the link keeps it ([`Id`]), the sides
//! of the leases the link holds for its host ([`Held`], [`Decode`]) with the
//! lease a frame ends ([`ended`]), and the ids of the asks a session's end
//! left unanswered ([`Unanswered`]).
//!
//! The state that holds them, and its operations, stand in the parent. So
//! does an asker's record of an ask that outlived its wait ([`Kept`]).
//!
//! [`Kept`]: super::Kept

use std::{
    borrow::Borrow,
    collections::VecDeque,
    hash::{Hash, Hasher},
    mem,
    sync::Arc,
    time::Duration,
};

use rustc_hash::{FxHashMap, FxHashSet};
use tokio::time::Instant;

use super::{ID_KEPT, KEYS_LEFT, PIN_GENERATION, UNANSWERED};
use crate::{
    engine::{decision::MAX_TARGETS, framework::admission::put_out::Mark},
    service::proto::{
        decision, gateway_frame, released, Decision, Lease, LeaseAssertion, Pin, Released, Side,
    },
    tracking::lease::REMEMBERED_FOR,
};

/// Where a keyed request, or a keyed side of a pair, was sent last: the
/// worker and the rank its `Dispatched` named, and the instant of that
/// report.
#[derive(Clone, Copy, Debug)]
pub(super) struct Pinned {
    worker: u64,
    rank: u32,
    pub(super) at: Instant,
}

/// The session pins a link lists: for each session key, where its last
/// request was sent ([`Pinned`]). The pin follows the dispatch, as
/// a controller's own table does, and it stays behind the request's end:
/// a page lists a session that idles.
///
/// The keys stand in two generations. A dispatch writes the younger one.
/// Once that holds [`PIN_GENERATION`] keys and a key outside it is sent,
/// it becomes the older one, and the keys of the older one before it
/// leave: those no request was sent of while a whole generation of other
/// keys was. So the two hold 65,536 keys at the most, what a hello counts.
///
/// A dispatch pays one write of a map. At most one dispatch in 32,768
/// turns the generations, and that one pays two more things under the
/// same lock: a map of a generation's size is made, and the older
/// generation is freed whole. No pass walks the table.
///
/// The link applies no idle time of its own. It lists a key however long
/// the session idled, and the controller restores none past its rules'
/// idle time.
///
/// The pins stand in the link's state, under the lock a report takes
/// already, and leave with the link.
#[derive(Debug, Default)]
pub(super) struct Pins {
    pub(super) young: FxHashMap<u64, Pinned>,
    old: FxHashMap<u64, Pinned>,
}

impl Pins {
    /// A request of the session `key` was sent to `to` at `now`: a single,
    /// or one side of a pair under that side's own key.
    pub(super) fn sent(&mut self, key: u64, to: (u64, u32), now: Instant) {
        if self.young.len() >= PIN_GENERATION && !self.young.contains_key(&key) {
            let next = FxHashMap::with_capacity_and_hasher(PIN_GENERATION, Default::default());
            self.old = mem::replace(&mut self.young, next);
        }
        let (worker, rank) = to;
        let pinned = Pinned {
            worker,
            rank,
            at: now,
        };
        self.young.insert(key, pinned);
    }

    /// What a hello's pages say of the pins at `now`: each key once, by
    /// its newest dispatch, with the time since it. A time longer than the
    /// page's field can say, 49.7 days, is stated at the field's most: a
    /// controller reads that as this long or longer. The model is stated
    /// empty: a session's key holds its model already.
    pub(super) fn listed(&self, now: Instant) -> Vec<Pin> {
        let older = self.old.iter();
        let older = older.filter(|(key, _)| !self.young.contains_key(*key));
        let said = |(key, pinned): (&u64, &Pinned)| Pin {
            key: *key,
            worker_id: pinned.worker,
            dp_rank: pinned.rank,
            idle_ms: u32::try_from(now.saturating_duration_since(pinned.at).as_millis())
                .unwrap_or(u32::MAX),
            model: String::new(),
            // Stated where the hello is made, off the link's keys.
            worker_key: 0,
        };
        self.young.iter().chain(older).map(said).collect()
    }
}

/// The registration key of each worker a page can name, by the worker's
/// id: the key's fingerprint as the worker's row stated it, kept where the
/// link's keeper lays the row ([`Link::key_row`], [`Link::key_rows`]). A
/// hello's pages state it beside the worker of a side and of a pin. A
/// controller that lists no worker under the id finds the worker by it.
///
/// A row of the keeper's list of workers stands in `listed`. One that left
/// the list keeps its key in two generations, as the pins stand in theirs
/// ([`Pins`]): a side the link still holds and a session's pin can name a
/// worker that left. A leave writes the younger generation. Once that
/// holds [`KEYS_LEFT`] workers it becomes the older one, and the keys of
/// the older one before it are forgotten. So the link keeps the keys of at
/// least the [`KEYS_LEFT`] workers that left last, and of twice as many at
/// the most. A worker the keys do not hold is stated with no key: its side
/// or its pin is restored by its id alone.
///
/// The keys stand under a lock of their own. The keeper writes them behind
/// a lay of its watch and a hello reads them: no request's road takes that
/// lock. A link with no keeper holds none.
///
/// [`Link::key_rows`]: super::Link::key_rows
/// [`Link::key_row`]: super::Link::key_row
#[derive(Debug, Default)]
pub(super) struct Keys {
    listed: FxHashMap<u64, u64>,
    left: [FxHashMap<u64, u64>; 2],
}

impl Keys {
    /// The key the row of `worker` stated, and 0 for a worker the keys do
    /// not hold.
    pub(super) fn of(&self, worker: u64) -> u64 {
        let [young, old] = &self.left;
        let listed = self.listed.get(&worker);
        let held = listed.or_else(|| young.get(&worker).or_else(|| old.get(&worker)));
        held.copied().unwrap_or(0)
    }

    /// `worker` left the list, with the key its row stated.
    fn leaves(&mut self, worker: u64, key: u64) {
        let [young, old] = &mut self.left;
        if young.len() >= KEYS_LEFT {
            *old = mem::take(young);
        }
        young.insert(worker, key);
    }

    /// One event of the keeper's watch ([`Link::key_row`]): the worker
    /// `left` stands in the list no more, and the worker `laid` entered it
    /// with its key. A worker the list did not hold leaves no key behind.
    ///
    /// [`Link::key_row`]: super::Link::key_row
    pub(super) fn row(&mut self, left: Option<u64>, laid: Option<(u64, u64)>) {
        if let Some(left) = left {
            if let Some(key) = self.listed.remove(&left) {
                self.leaves(left, key);
            }
        }
        if let Some((laid, key)) = laid {
            self.listed.insert(laid, key);
        }
    }

    /// A snapshot of the keeper's watch ([`Link::key_rows`]): `listed` is
    /// its list of workers whole. Every worker the keys listed that it
    /// does not hold left the list.
    ///
    /// [`Link::key_rows`]: super::Link::key_rows
    pub(super) fn rows(&mut self, listed: FxHashMap<u64, u64>) {
        let before = mem::replace(&mut self.listed, listed);
        for (worker, key) in before {
            if !self.listed.contains_key(&worker) {
                self.leaves(worker, key);
            }
        }
    }
}

/// A request's id as the link keeps it: the key of its pending ask, its
/// asker's handle, and each side its answer books hold one. An id of
/// [`ID_KEPT`] bytes or fewer is kept in place, so the link allocates
/// nothing for it. A longer one is shared. Two ids are equal where their
/// bytes are, and an id hashes as its bytes do: a table keyed by ids is
/// read by an id's bytes.
#[derive(Clone, Debug)]
pub(super) enum Id {
    Kept { length: u8, bytes: [u8; ID_KEPT] },
    Shared(Arc<[u8]>),
}

impl Id {
    pub(super) fn of(id: &[u8]) -> Self {
        let mut bytes = [0; ID_KEPT];
        match (u8::try_from(id.len()), bytes.get_mut(..id.len())) {
            (Ok(length), Some(kept)) => {
                kept.copy_from_slice(id);
                Self::Kept { length, bytes }
            }
            _ => Self::Shared(Arc::from(id)),
        }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Kept { length, bytes } => bytes.get(..usize::from(*length)).unwrap_or(bytes),
            Self::Shared(id) => id,
        }
    }
}

impl PartialEq for Id {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for Id {}

impl Hash for Id {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_slice().hash(state);
    }
}

impl Borrow<[u8]> for Id {
    fn borrow(&self) -> &[u8] {
        self.as_slice()
    }
}

/// One side of a lease the link holds for its host: what a page says of
/// it. A single's lease is one side. A pair's is two under one id, its
/// prefill and its decode ([`Decode`]).
#[derive(Clone, Debug)]
pub(super) struct Held {
    pub(super) lease: Lease,
    request: Id,
    // The side's targets in its pick, each by its worker and rank: a
    // dispatch names one by its index.
    targets: [(u64, u32); MAX_TARGETS],
    // The index its `Dispatched` named, once that report was made.
    pub(super) sent: Option<u32>,
    // When its asker took the side's answer. A pair's decode no dispatch
    // was reported of is dated anew as its prefill leaves: the span it
    // lapses by counts from there. A dispatched side keeps its date.
    pub(super) made: Instant,
    // A pair's decode that its first decision named and no call issued.
    chosen: bool,
    // The mark of the wait that its host took for the request being put
    // out, where it took one ([`Held::waits`]): the frame by which its
    // controller names the lease takes it.
    wait: Option<Arc<Mark>>,
}

/// A pair's decode side the link holds, beside the pair's prefill.
#[derive(Clone, Debug)]
pub(super) struct Decode {
    pub(super) side: Held,
    // The decodes the first decision named, where it issued none: the side
    // holds them again once an ask takes a call's issue back.
    named: Option<[(u64, u32); MAX_TARGETS]>,
}

impl Decode {
    /// A pair's decode as an answer books it: `side`, beside the decodes
    /// its first decision named where it issued none ([`Held::named`]).
    #[inline]
    pub(super) fn of(side: Held) -> Self {
        let named = side.named();
        Self { side, named }
    }

    /// A decode call's answer takes the side's place, where the side
    /// stands chosen ([`Held::stands_chosen`]). A side that a call issued
    /// or a dispatch booked stays, and `called` is let go. The side that
    /// takes the place keeps the mark of the wait that the pair's host
    /// took ([`Held::replaced_by`]): the pair is one request.
    #[inline]
    pub(super) fn called(&mut self, called: Held) {
        if self.side.stands_chosen() {
            self.side.replaced_by(called);
        }
    }

    /// The pair's host takes the wait for its request being put out, as
    /// its decode side bears it ([`Held::waits_as`]): `prefill` is the
    /// mark that the pair's prefill bears, where the link holds that side.
    #[inline]
    pub(super) fn waits_as(&mut self, prefill: Option<Arc<Mark>>) -> Arc<Mark> {
        self.side.waits_as(prefill)
    }

    /// The mark of the wait that the pair's host took, where the side
    /// bears one ([`Held::wait`]).
    #[inline]
    pub(super) fn wait(&self) -> Option<Arc<Mark>> {
        self.side.wait()
    }

    /// The pair's prefill left: whether the decode stays behind it. A side
    /// that stands chosen leaves with its prefill. Any other stays, and
    /// counts its span from here where no dispatch of it was reported
    /// ([`Held::dated_anew`]).
    #[inline]
    #[must_use]
    pub(super) fn stays_behind_its_prefill(&mut self) -> bool {
        if self.side.stands_chosen() {
            return false;
        }
        self.side.dated_anew();
        true
    }

    /// Whether a controller can file nothing of the side at `now`
    /// ([`Held::lapsed`]).
    #[inline]
    pub(super) fn lapsed(&self, now: Instant) -> bool {
        self.side.lapsed(now)
    }

    /// The side as a hello lists it: a copy.
    #[inline]
    pub(super) fn listed(&self) -> Held {
        self.side.clone()
    }

    /// A `Dispatched` names the target at `index` of the side's pick
    /// ([`Held::dispatched`]).
    #[inline]
    pub(super) fn dispatched(&mut self, index: u32) -> Option<(u64, (u64, u32))> {
        self.side.dispatched(index)
    }

    /// A decode call asked again takes back the issue of an earlier call
    /// that no dispatch named (`DecideRequest.again`): the side stands
    /// chosen again, on the decodes the first decision named.
    pub(super) fn taken_back(&mut self) {
        if let Some(named) = self.named {
            self.side.chosen_again(named);
        }
    }
}

impl Held {
    /// The sides `decision` books for the request `request`, by their
    /// lease's id: the lease's own side, then a pair's decode side. A
    /// single's lease is its own side alone. A pair's pick is its prefill
    /// and its decode: issued beside it, or chosen where the pick issues
    /// the prefill alone and names a decode beside its first target. A
    /// decode call's answer is the decode side alone. `None` for a
    /// decision a page lists nothing of: a shed, an encode's lease, and one
    /// whose pick holds no first target.
    pub(super) fn of(
        decision: &Decision,
        request: &Id,
    ) -> Option<(u64, Option<Self>, Option<Self>)> {
        let Some(decision::Outcome::Pick(pick)) = &decision.outcome else {
            return None;
        };
        let (own, issued) = match decision.leases.as_slice() {
            [own] => (own, None),
            [own, decode] if decode.id == own.id && decode.side() == Side::Decode => {
                (own, Some(*decode))
            }
            _ => return None,
        };
        let made = Instant::now();
        // A decode side stands on the decode beside each target.
        let side = |lease: Lease, decode: bool| {
            let mut targets = [(0, 0); MAX_TARGETS];
            for (kept, target) in targets.iter_mut().zip(&pick.targets) {
                let beside = target.pair.as_ref();
                let beside = beside.map(|pair| (pair.decode_id, pair.decode_dp_rank));
                *kept = if decode {
                    beside.unwrap_or_default()
                } else {
                    (target.id, target.dp_rank)
                };
            }
            let held = Self {
                lease,
                request: request.clone(),
                targets,
                sent: None,
                made,
                chosen: false,
                wait: None,
            };
            held.target(0).map(|_| held)
        };
        let sides = match (own.side(), issued) {
            (Side::Single, None) => (side(*own, false), None),
            (Side::Decode, None) => (None, side(*own, true)),
            (Side::Prefill, issued) => {
                // The side no lease was issued for is stated under the
                // prefill's, as its controller files it. The link knows no
                // session key of it.
                let named = Lease {
                    side: Side::Decode.into(),
                    session_key: 0,
                    ..*own
                };
                let mut decode = side(issued.unwrap_or(named), true);
                if let Some(decode) = &mut decode {
                    decode.chosen = issued.is_none();
                }
                (Some(side(*own, false)?), decode)
            }
            _ => return None,
        };
        let listed = own.id != 0 && (sides.0.is_some() || sides.1.is_some());
        listed.then_some((own.id, sides.0, sides.1))
    }

    /// The worker and the rank at `index` of the pick, where it holds a
    /// target there.
    fn target(&self, index: u32) -> Option<(u64, u32)> {
        let target = *self.targets.get(usize::try_from(index).ok()?)?;
        (target.0 != 0).then_some(target)
    }

    /// Whether a controller can file nothing of the lease at `now`: no
    /// dispatch of it was reported, and its dispatch deadline passed
    /// longer ago than a file remembers a lease behind that end
    /// ([`REMEMBERED_FOR`]). A `Dispatched` said later files nothing, at
    /// the leader that issued the lease or at one that restored it.
    pub(super) fn lapsed(&self, now: Instant) -> bool {
        let span = Duration::from_millis(self.lease.dispatch_ttl_ms.into()) + REMEMBERED_FOR;
        self.sent.is_none() && now.saturating_duration_since(self.made) > span
    }

    /// What a page says of the side at `now`: dispatched on the worker
    /// its report named, or waiting on the first target of its pick. That
    /// is the one a `Dispatched` names by index 0, where a controller that
    /// did not issue the lease files it. A decode no call issued is stated
    /// chosen until its dispatch. The worker's key is stated where the
    /// hello is made, off the link's keys ([`Shared::hello`]).
    ///
    /// [`Shared::hello`]: super::session::Shared::hello
    pub(super) fn asserted(&self, now: Instant) -> LeaseAssertion {
        let index = self.sent.unwrap_or(0);
        let (worker_id, dp_rank) = self.target(index).unwrap_or_default();
        LeaseAssertion {
            lease: Some(self.lease),
            request_id: self.request.as_slice().to_vec(),
            worker_id,
            dp_rank,
            dispatched: self.sent.is_some(),
            age_ms: u32::try_from(now.duration_since(self.made).as_millis()).unwrap_or(u32::MAX),
            chosen: self.stands_chosen(),
            worker_key: 0,
        }
    }

    /// The side's host takes the wait for its request being put out: the
    /// mark of that wait, which the side keeps until it leaves the link. A
    /// host that takes the wait again is handed the same mark.
    pub(super) fn waits(&mut self) -> Arc<Mark> {
        Arc::clone(self.wait.get_or_insert_with(|| Arc::new(Mark::new())))
    }

    /// [`Self::waits`] for a pair's decode side. A pair is one request, and
    /// its host takes one wait for it: the side bears `prefill`, the mark
    /// its prefill bears, and a mark of its own where the prefill left the
    /// link.
    fn waits_as(&mut self, prefill: Option<Arc<Mark>>) -> Arc<Mark> {
        match prefill {
            Some(mark) => Arc::clone(self.wait.insert(mark)),
            None => self.waits(),
        }
    }

    /// `called` takes the side's place ([`Decode::called`]) and bears the
    /// mark of the wait that the side bore, where its host took one.
    fn replaced_by(&mut self, called: Self) {
        let wait = self.wait.take();
        *self = called;
        self.wait = wait;
    }

    /// The mark of the wait that the side's host took, where it took one.
    pub(super) fn wait(&self) -> Option<Arc<Mark>> {
        self.wait.clone()
    }

    /// Whether the side still stands chosen: a pair's decode that its
    /// first decision named, that no call issued and no dispatch booked.
    fn stands_chosen(&self) -> bool {
        self.chosen && self.sent.is_none()
    }

    /// The decodes a chosen side stands on, as its first decision named
    /// them: `None` for a side that decision did not name so.
    fn named(&self) -> Option<[(u64, u32); MAX_TARGETS]> {
        self.chosen.then_some(self.targets)
    }

    /// The side stands chosen again on `named`, the decodes its first
    /// decision named ([`Decode::taken_back`]). A side a dispatch was
    /// reported of stays as it is.
    fn chosen_again(&mut self, named: [(u64, u32); MAX_TARGETS]) {
        if self.sent.is_none() {
            self.targets = named;
            self.chosen = true;
        }
    }

    /// Whether the side is a single's lease.
    pub(super) fn single(&self) -> bool {
        self.lease.side() == Side::Single
    }

    /// A pair's prefill left ([`State::left`]): its decode counts its span
    /// from here, where no dispatch of it was reported. A dispatched side
    /// keeps its date.
    ///
    /// [`State::left`]: super::State::left
    fn dated_anew(&mut self) {
        if self.sent.is_none() {
            self.made = Instant::now();
        }
    }

    /// A `Dispatched` names the target at `index` of the side's pick
    /// ([`Shared::report`]): the side is marked sent there. The answer is
    /// the session key its lease states, and that target. `None`, and no
    /// mark, where the pick holds no target at the index.
    ///
    /// [`Shared::report`]: super::session::Shared::report
    pub(super) fn dispatched(&mut self, index: u32) -> Option<(u64, (u64, u32))> {
        let target = self.target(index)?;
        self.sent = Some(index);
        Some((self.lease.session_key, target))
    }
}

/// The lease `frame` ends, and the side of it: a completion's, or a
/// release's that names a lease. A release that names no side ends both
/// sides of a pair.
pub(super) fn ended(frame: &gateway_frame::Frame) -> Option<(u64, Side)> {
    match frame {
        gateway_frame::Frame::Completed(ended) => Some((ended.lease_id, ended.side())),
        gateway_frame::Frame::Released(
            released @ Released {
                what: Some(released::What::LeaseId(lease)),
                ..
            },
        ) => Some((*lease, released.side())),
        _ => None,
    }
}

/// The ids of the asks a session's end left with no answer read, for the
/// word of an ask sent again (`DecideRequest.again`). It holds
/// [`UNANSWERED`] ids at most, and drops the one it kept first for a new
/// one. The ids of one end are kept in no order of their own.
#[derive(Debug, Default)]
pub(super) struct Unanswered {
    pub(super) ids: FxHashSet<Id>,
    // The same ids, the oldest first.
    pub(super) oldest_first: VecDeque<Id>,
}

impl Unanswered {
    pub(super) fn keep(&mut self, id: &Id) {
        if !self.ids.insert(id.clone()) {
            return;
        }
        if self.oldest_first.len() == UNANSWERED {
            if let Some(oldest) = self.oldest_first.pop_front() {
                self.ids.remove(&oldest);
            }
        }
        self.oldest_first.push_back(id.clone());
    }

    /// Lets the id go: an ask under it left with the word.
    pub(super) fn said(&mut self, id: &[u8]) {
        if self.ids.remove(id) {
            self.oldest_first.retain(|kept| kept.as_slice() != id);
        }
    }

    /// Whether a session's end left an ask under `id` with no answer
    /// read: the next ask under it leaves with the word.
    pub(super) fn holds(&self, id: &Id) -> bool {
        self.ids.contains(id)
    }
}
