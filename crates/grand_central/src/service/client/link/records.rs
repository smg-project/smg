use std::{
    borrow::Borrow,
    collections::VecDeque,
    hash::{Hash, Hasher},
    mem,
    sync::{
        atomic::{
            AtomicU8,
            Ordering::{AcqRel, Acquire},
        },
        Arc,
    },
    time::Duration,
};

use rustc_hash::FxHashMap;
use tokio::time::Instant;

use super::{ID_KEPT, KEYS_LEFT, PIN_GENERATION, UNANSWERED};
use crate::{
    engine::{decision::MAX_TARGETS, framework::admission::put_out::Mark},
    service::proto::{
        decision, gateway_frame, released, Decision, Lease, LeaseAssertion, Pin, Released, Side,
    },
    tracking::lease::REMEMBERED_FOR,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct Pinned {
    worker: u64,
    rank: u32,
    pub(super) at: Instant,
}

/// A dispatch writes the younger of two generations; once it holds [`PIN_GENERATION`] keys and a
/// new key is sent, it replaces the older, so no pass walks the table.
#[derive(Debug, Default)]
pub(super) struct Pins {
    pub(super) young: FxHashMap<u64, Pinned>,
    old: FxHashMap<u64, Pinned>,
}

impl Pins {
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

    /// A time longer than the page's field can say, 49.7 days, is stated at the field's most; a
    /// controller reads that as this long or longer.
    pub(super) fn listed(&self, now: Instant) -> Vec<Pin> {
        let older = self.old.iter();
        let older = older.filter(|(key, _)| !self.young.contains_key(*key));
        let pin = |(key, pinned): (&u64, &Pinned)| Pin {
            key: *key,
            worker_id: pinned.worker,
            dp_rank: pinned.rank,
            idle_ms: u32::try_from(now.saturating_duration_since(pinned.at).as_millis())
                .unwrap_or(u32::MAX),
            model: String::new(),
            // Stated where the hello is made, off the link's keys.
            worker_key: 0,
        };
        self.young.iter().chain(older).map(pin).collect()
    }
}

#[derive(Debug, Default)]
pub(super) struct Keys {
    listed: FxHashMap<u64, u64>,
    left: [FxHashMap<u64, u64>; 2],
}

impl Keys {
    /// Returns 0 for a worker the keys do not hold.
    pub(super) fn of(&self, worker: u64) -> u64 {
        let [young, old] = &self.left;
        let listed = self.listed.get(&worker);
        let key = listed.or_else(|| young.get(&worker).or_else(|| old.get(&worker)));
        key.copied().unwrap_or(0)
    }

    fn leaves(&mut self, worker: u64, key: u64) {
        let [young, old] = &mut self.left;
        if young.len() >= KEYS_LEFT {
            *old = mem::take(young);
        }
        young.insert(worker, key);
    }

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

    pub(super) fn rows(&mut self, listed: FxHashMap<u64, u64>) {
        let before = mem::replace(&mut self.listed, listed);
        for (worker, key) in before {
            if !self.listed.contains_key(&worker) {
                self.leaves(worker, key);
            }
        }
    }
}

/// An id of [`ID_KEPT`] bytes or fewer is kept in place, a longer one is shared; an id hashes as
/// its bytes do, so a table keyed by ids is read by an id's bytes.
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

#[derive(Clone, Debug)]
pub(super) struct Held {
    pub(super) lease: Lease,
    request: Id,
    targets: [(u64, u32); MAX_TARGETS],
    pub(super) sent: Option<u32>,
    // When its asker took the side's answer. A pair's decode with no dispatch reported is dated
    // anew as its prefill leaves ([`Held::dated_anew`]); a dispatched side keeps its date.
    pub(super) made: Instant,
    chosen: bool,
    /// Its host said that the pair waits ahead of its send: the controller holds it at any age.
    pub(super) held_back: bool,
    wait: Option<Arc<Mark>>,
}

#[derive(Clone, Debug)]
pub(super) struct DecodeGate(Arc<AtomicU8>);

impl DecodeGate {
    const OPEN: u8 = 0;
    const ACCEPTED: u8 = 1;
    const CALLER_CANCELLED: u8 = 2;
    const SESSION_CLOSED: u8 = 3;

    fn new() -> Self {
        Self(Arc::new(AtomicU8::new(Self::OPEN)))
    }

    pub(super) fn accept(&self) -> bool {
        self.0
            .compare_exchange(Self::OPEN, Self::ACCEPTED, AcqRel, Acquire)
            .is_ok()
    }

    pub(super) fn cancel_by_caller(&self) -> bool {
        self.0
            .compare_exchange(Self::OPEN, Self::CALLER_CANCELLED, AcqRel, Acquire)
            .is_ok()
    }

    fn cancel_by_session(&self) -> Result<(), u8> {
        self.0
            .compare_exchange(Self::OPEN, Self::SESSION_CLOSED, AcqRel, Acquire)
            .map(|_| ())
    }

    fn state(&self) -> u8 {
        self.0.load(Acquire)
    }

    pub(super) fn is_open(&self) -> bool {
        self.state() == Self::OPEN
    }
}

#[derive(Clone, Debug)]
struct ProvisionalDecode {
    call: u64,
    session: u64,
    previous: Option<Held>,
    gate: DecodeGate,
}

#[derive(Clone, Debug)]
pub(super) struct Decode {
    pub(super) side: Held,
    named: Option<[(u64, u32); MAX_TARGETS]>,
    provisional: Option<Box<ProvisionalDecode>>,
}

impl Decode {
    #[inline]
    pub(super) fn of(side: Held) -> Self {
        let named = side.named();
        Self {
            side,
            named,
            provisional: None,
        }
    }

    #[inline]
    pub(super) fn called(&mut self, called: Held, call: u64, session: u64) -> Option<DecodeGate> {
        if !self.side.still_chosen() {
            return None;
        }
        let gate = DecodeGate::new();
        let previous = Some(self.side.replaced_by(called));
        self.provisional = Some(Box::new(ProvisionalDecode {
            call,
            session,
            previous,
            gate: gate.clone(),
        }));
        Some(gate)
    }

    fn restore_previous(&mut self, prev: Held, prefill: bool) -> Held {
        let replaced = self.side.replaced_by(prev);
        if !prefill {
            self.side.dated_anew();
        }
        replaced
    }

    pub(super) fn cancel_provisional(
        &mut self,
        session: u64,
        id: &[u8],
        prefill: bool,
    ) -> Option<(u64, DecodeGate)> {
        if self.side.sent.is_some() || self.side.request.as_slice() != id {
            return None;
        }
        let p = self.provisional.as_mut().filter(|p| p.session == session)?;
        if p.gate.state() != DecodeGate::CALLER_CANCELLED && !p.gate.cancel_by_caller() {
            return None;
        }
        let (call, gate, prev) = (p.call, p.gate.clone(), p.previous.take());
        if let Some(prev) = prev {
            let _ = self.restore_previous(prev, prefill);
        }
        Some((call, gate))
    }

    pub(super) fn reconcile_provisional(
        &mut self,
        open_session: Option<u64>,
        prefill: bool,
    ) -> (Option<Id>, bool) {
        if self.side.sent.is_some() {
            self.provisional = None;
            return (None, false);
        }
        let Some(p) = self.provisional.as_mut() else {
            return (None, false);
        };
        let state = if open_session == Some(p.session) {
            p.gate.state()
        } else {
            match p.gate.cancel_by_session() {
                Ok(()) => {
                    let cancelled = self
                        .provisional
                        .take()
                        .and_then(|p| p.previous)
                        .map(|prev| self.restore_previous(prev, prefill).request);
                    return (cancelled, !prefill && self.side.still_chosen());
                }
                Err(state) => state,
            }
        };
        match state {
            DecodeGate::OPEN => {}
            DecodeGate::CALLER_CANCELLED => {
                if let Some(prev) = p.previous.take() {
                    let _ = self.restore_previous(prev, prefill);
                }
            }
            _ => self.provisional = None,
        }
        (None, false)
    }

    #[inline]
    pub(super) fn restore(&mut self, call: u64, prefill: bool) -> bool {
        if self.side.sent.is_some() {
            self.provisional = None;
            return false;
        }
        let Some(p) = self.provisional.take_if(|p| p.call == call) else {
            return false;
        };
        if p.gate.state() != DecodeGate::CALLER_CANCELLED && !p.gate.cancel_by_caller() {
            return false;
        }
        if let Some(prev) = p.previous {
            let _ = self.restore_previous(prev, prefill);
        }
        true
    }

    #[inline]
    pub(super) fn waits_as(&mut self, prefill: Option<Arc<Mark>>) -> Arc<Mark> {
        self.side.waits_as(prefill)
    }

    #[inline]
    pub(super) fn wait(&self) -> Option<Arc<Mark>> {
        self.side.wait()
    }

    #[inline]
    pub(super) fn take_wait(&mut self) -> Option<Arc<Mark>> {
        self.side.take_wait()
    }

    #[inline]
    #[must_use]
    pub(super) fn stays_behind_its_prefill(&mut self) -> bool {
        if self.side.still_chosen() && self.provisional.is_none() {
            return false;
        }
        self.side.dated_anew();
        true
    }

    #[inline]
    pub(super) fn lapsed(&self, now: Instant) -> bool {
        self.side.lapsed(now)
    }

    #[inline]
    pub(super) fn listed(&self) -> Held {
        self.side.clone()
    }

    #[inline]
    pub(super) fn dispatched(&mut self, index: u32) -> Option<(u64, (u64, u32))> {
        let target = self.side.dispatched(index)?;
        self.provisional = None;
        Some(target)
    }

    pub(super) fn taken_back(&mut self) {
        if let Some(named) = self.named {
            self.provisional = None;
            self.side.chosen_again(named);
        }
    }
}

impl Held {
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
                held_back: false,
                wait: None,
            };
            held.target(0).map(|_| held)
        };
        let sides = match (own.side(), issued) {
            (Side::Single, None) => (side(*own, false), None),
            (Side::Decode, None) => (None, side(*own, true)),
            (Side::Prefill, issued) => {
                // The side no lease was issued for is stated under the prefill's, as its controller
                // files it.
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

    fn target(&self, index: u32) -> Option<(u64, u32)> {
        let target = *self.targets.get(usize::try_from(index).ok()?)?;
        (target.0 != 0).then_some(target)
    }

    /// A controller can file nothing of the lease: no dispatch and no hold was reported and its
    /// dispatch deadline passed longer ago than [`REMEMBERED_FOR`].
    pub(super) fn lapsed(&self, now: Instant) -> bool {
        let span = Duration::from_millis(self.lease.dispatch_ttl_ms.into()) + REMEMBERED_FOR;
        let waits = self.sent.is_none() && !self.held_back;
        waits && now.saturating_duration_since(self.made) > span
    }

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
            chosen: self.still_chosen(),
            worker_key: 0,
        }
    }

    pub(super) fn waits(&mut self) -> Arc<Mark> {
        Arc::clone(self.wait.get_or_insert_with(|| Arc::new(Mark::new())))
    }

    /// A pair is one request and its host takes one wait for it: the side bears `prefill`'s mark,
    /// and a mark of its own where the prefill left the link.
    fn waits_as(&mut self, prefill: Option<Arc<Mark>>) -> Arc<Mark> {
        match prefill {
            Some(mark) => Arc::clone(self.wait.insert(mark)),
            None => self.waits(),
        }
    }

    fn replaced_by(&mut self, called: Self) -> Self {
        let wait = self.wait.take();
        let previous = mem::replace(self, called);
        self.wait = wait;
        previous
    }

    pub(super) fn wait(&self) -> Option<Arc<Mark>> {
        self.wait.clone()
    }

    pub(super) fn take_wait(&mut self) -> Option<Arc<Mark>> {
        self.wait.take()
    }

    pub(super) fn still_chosen(&self) -> bool {
        self.chosen && self.sent.is_none()
    }

    fn named(&self) -> Option<[(u64, u32); MAX_TARGETS]> {
        self.chosen.then_some(self.targets)
    }

    fn chosen_again(&mut self, named: [(u64, u32); MAX_TARGETS]) {
        if self.sent.is_none() {
            self.targets = named;
            self.chosen = true;
        }
    }

    pub(super) fn single(&self) -> bool {
        self.lease.side() == Side::Single
    }

    fn dated_anew(&mut self) {
        if self.sent.is_none() {
            self.made = Instant::now();
        }
    }

    pub(super) fn dispatched(&mut self, index: u32) -> Option<(u64, (u64, u32))> {
        let target = self.target(index)?;
        self.sent = Some(index);
        Some((self.lease.session_key, target))
    }
}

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

#[derive(Debug, Default)]
pub(super) struct Unanswered {
    pub(super) ids: FxHashMap<Id, u64>,
    pub(super) oldest_first: VecDeque<(u64, Id)>,
    next_seq: u64,
}

impl Unanswered {
    pub(super) fn keep(&mut self, id: &Id) {
        if self.ids.contains_key(id) {
            return;
        }
        while self.ids.len() >= UNANSWERED {
            let Some((seq, oldest)) = self.oldest_first.pop_front() else {
                break;
            };
            if self.ids.get(&oldest) == Some(&seq) {
                self.ids.remove(&oldest);
            }
        }
        if self.oldest_first.len() >= 2 * UNANSWERED {
            self.oldest_first
                .retain(|(seq, id)| self.ids.get(id) == Some(seq));
        }
        self.next_seq += 1;
        self.ids.insert(id.clone(), self.next_seq);
        self.oldest_first.push_back((self.next_seq, id.clone()));
    }

    pub(super) fn forget(&mut self, id: &[u8]) {
        self.ids.remove(id);
        if self.ids.is_empty() {
            self.oldest_first.clear();
        }
    }

    pub(super) fn contains(&self, id: &Id) -> bool {
        self.ids.contains_key(id)
    }
}
