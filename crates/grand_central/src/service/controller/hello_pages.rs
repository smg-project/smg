//! The pages of a `Hello`: the leases and pins a gateway still holds, sent behind its `Hello` and
//! ahead of its `Welcome`; a controller that took the lead learns requests in flight here.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc,
    },
    time::Instant,
};

use rustc_hash::FxHashMap;
use tonic::Status;

use super::lifecycle;
use crate::{
    engine::{
        decision::{Pair, Target, Targets},
        sticky_sessions::SessionVerdict,
        view::{fingerprint, Session, WorkerId},
        Engine,
    },
    service::{
        proto,
        protocol::{
            frame_ranges::{HELLO_LEASES, MAX_REQUEST_ID},
            PAGED_FROM, PAGE_NAMED,
        },
    },
    store::{
        DecodeMark, DecodeSide, GatewayId, Hand, LeaseRecord, LeaseState, Listed, MemoryStore,
        PickRecord, Sides,
    },
    tracking::lease::{
        Dispatch, Lease, LeaseId, LeaseKind, ReleaseReason, Said, Side, DISPATCH_TTL,
    },
};

/// No store bounds leases, so the session does.
pub(crate) const LEASES_MAX: u32 = HELLO_LEASES;

const STEP: usize = 512;

#[derive(Clone, Debug, Default)]
pub(crate) struct RestoreCounts(Arc<[[AtomicU64; 2]; 2]>);

impl RestoreCounts {
    pub(crate) fn welcomed(&self, listed: [u32; 2], restored: [u32; 2]) {
        for (([stands, rest], listed), restored) in self.0.iter().zip(listed).zip(restored) {
            stands.fetch_add(u64::from(restored), Relaxed);
            rest.fetch_add(u64::from(listed.saturating_sub(restored)), Relaxed);
        }
    }

    pub(crate) fn read(&self) -> [[u64; 2]; 2] {
        let read = |counts: &[AtomicU64; 2]| counts.each_ref().map(|count| count.load(Relaxed));
        self.0.each_ref().map(read)
    }
}

/// `model` is not read: a session's value holds its model already.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pinned {
    key: u64,
    worker: WorkerId,
    /// The fingerprint of the worker's registration key, as the page states it: 0 for none.
    worker_key: u64,
    idle_ms: u32,
    rank: u16,
}

impl Pinned {
    /// The pin `said`; `None` for one that names no key, no worker or a rank past sixteen bits:
    /// it is read and not restored, and ends no session.
    fn of(said: &proto::Pin) -> Option<Self> {
        let rank = u16::try_from(said.dp_rank).ok()?;
        (said.key != 0 && said.worker_id != 0).then_some(Self {
            key: said.key,
            worker: WorkerId(said.worker_id),
            worker_key: said.worker_key,
            idle_ms: said.idle_ms,
            rank,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Asserted {
    lease: Lease,
    /// The fingerprint of that worker's registration key, as the page states it: 0 for none.
    worker_key: u64,
    request: u64,
    term: u64,
    rank: u16,
    dispatched: bool,
    chosen: bool,
    mirror: bool,
}

const fn place(side: Side) -> u8 {
    match side {
        Side::Single => 0,
        Side::Prefill => 1,
        Side::Decode | Side::Encode => 2,
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Pages {
    counted: (u32, u32),
    listed: (u32, u32),
    sides: Vec<Asserted>,
    pins: Vec<Pinned>,
    last: bool,
}

impl Pages {
    pub(crate) fn counted(hello: &proto::Hello, protocol: u32) -> Result<Option<Self>, Status> {
        let counted = (hello.lease_count, hello.pin_count);
        if protocol < PAGED_FROM || counted == (0, 0) {
            return Ok(None);
        }
        if counted.0.max(counted.1) > LEASES_MAX {
            return Err(Status::resource_exhausted(format!(
                "Hello counts {} leases and {} pins: a Hello counts {LEASES_MAX} of each at most",
                counted.0, counted.1
            )));
        }
        Ok(Some(Self {
            counted,
            listed: (0, 0),
            sides: Vec::new(),
            pins: Vec::new(),
            last: false,
        }))
    }

    pub(crate) const fn whole(&self) -> bool {
        self.last
    }

    pub(crate) const fn leases(&self) -> u32 {
        self.listed.0
    }

    pub(crate) const fn pins(&self) -> u32 {
        self.listed.1
    }

    /// A gateway's vetoes ride its `Hello`, not its pages; each error begins with the page's name
    /// ([`PAGE_NAMED`]), by which a link tells a refusal of its pages.
    pub(crate) fn page(&mut self, page: &proto::HelloPage) -> Result<(), Status> {
        let more = |held: u32, listed: usize| {
            held.saturating_add(u32::try_from(listed).unwrap_or(u32::MAX))
        };
        let listed = (
            more(self.listed.0, page.leases.len()),
            more(self.listed.1, page.pins.len()),
        );
        if listed.0 > self.counted.0 || listed.1 > self.counted.1 {
            return Err(Status::invalid_argument(format!(
                "{PAGE_NAMED} lists past its Hello's counts: {} leases of {} and {} pins of {}",
                listed.0, self.counted.0, listed.1, self.counted.1
            )));
        }
        if listed == self.listed && !page.last {
            return Err(Status::invalid_argument(format!(
                "{PAGE_NAMED} lists no lease and no pin and is not the last"
            )));
        }
        let mut sides = Vec::with_capacity(page.leases.len());
        for (at, said) in page.leases.iter().enumerate() {
            sides.extend(asserted(at, said)?);
        }
        self.sides.append(&mut sides);
        self.pins.extend(page.pins.iter().filter_map(Pinned::of));
        self.listed = listed;
        self.last = page.last;
        if self.last {
            let stands = |side: &Asserted| (side.lease.id.0, place(side.lease.side), side.mirror);
            self.sides.sort_unstable_by_key(stands);
            self.sides.dedup_by_key(|side| stands(side));
            joined(&self.sides)?;
            self.pins.sort_unstable_by_key(|pin| (pin.key, pin.idle_ms));
            self.pins.dedup_by_key(|pin| pin.key);
        }
        Ok(())
    }

    pub(crate) fn steps(&self) -> impl Iterator<Item = &[Asserted]> {
        let mut rest = self.sides.as_slice();
        std::iter::from_fn(move || {
            let last = rest.len().min(STEP).checked_sub(1)?;
            let parted = rest.get(last).zip(rest.get(last + 1));
            let parted = parted.is_some_and(|(last, next)| last.lease.id == next.lease.id);
            let (step, later) = rest.split_at_checked(last + 1 + usize::from(parted))?;
            rest = later;
            Some(step)
        })
    }

    fn lists(&self, id: LeaseId, side: Option<Side>, mirror: bool) -> bool {
        let from = self
            .sides
            .partition_point(|listed| listed.lease.id.0 < id.0);
        let listed = self.sides.iter().skip(from);
        let mut listed = listed.take_while(|listed| listed.lease.id == id);
        listed.any(|listed| {
            listed.mirror == mirror && side.is_none_or(|side| listed.lease.side == side)
        })
    }

    /// Whether a page lists a side of a pair this build restores: its gateway's build lists pairs.
    fn lists_pairs(&self) -> bool {
        let pair = |listed: &Asserted| listed.lease.side != Side::Single;
        self.sides.iter().any(pair)
    }

    pub(crate) fn pin_steps(&self) -> impl Iterator<Item = &[Pinned]> {
        self.pins.chunks(STEP)
    }

    /// The answer is whether the step was whole; a side or pin follows its stated key only to a
    /// member whose key alone has that fingerprint.
    pub(crate) fn follow_keys(&mut self, store: &MemoryStore, read: &mut KeysRead) -> bool {
        let sides = self.sides.iter_mut();
        let sides = sides.map(|side| (&mut side.lease.booked, side.worker_key));
        let pins = self.pins.iter_mut();
        let pins = pins.map(|pin| (&mut pin.worker, pin.worker_key));
        let from = read.rows;
        for (worker, key) in sides.chain(pins).skip(from).take(STEP) {
            read.rows += 1;
            if key == 0 || store.holds(*worker) {
                continue;
            }
            let members = read.members.get_or_insert_with(|| by_key(store.keyed()));
            if let Some(Some(member)) = members.get(&key) {
                *worker = *member;
            }
        }
        read.rows - from == STEP
    }
}

#[derive(Debug, Default)]
pub(crate) struct KeysRead {
    rows: usize,
    members: Option<FxHashMap<u64, Option<WorkerId>>>,
}

fn by_key(keyed: Vec<(WorkerId, u64)>) -> FxHashMap<u64, Option<WorkerId>> {
    let mut members = FxHashMap::default();
    for (member, key) in keyed {
        let named = members.entry(key);
        named
            .and_modify(|shared| *shared = None)
            .or_insert(Some(member));
    }
    members
}

/// `chosen` is not read of a pair's prefill, so its pair does not read as one whose prefill ended,
/// and the inverse rule finds the side listed.
fn asserted(at: usize, said: &proto::LeaseAssertion) -> Result<Option<Asserted>, Status> {
    let wrong = |field: &str, why: &str| {
        Status::invalid_argument(format!("{PAGE_NAMED}.leases[{at}].{field} {why}"))
    };
    let none = "names none this version knows";
    let Some(lease) = said.lease.as_ref() else {
        return Err(wrong("lease", "is not stated"));
    };
    let side = match proto::Side::try_from(lease.side) {
        Ok(proto::Side::Single) => Some(Side::Single),
        Ok(proto::Side::Prefill) => Some(Side::Prefill),
        Ok(proto::Side::Decode) => Some(Side::Decode),
        Ok(proto::Side::Encode) => None,
        Ok(proto::Side::Unspecified) | Err(_) => return Err(wrong("lease.side", none)),
    };
    let kind = match proto::LeaseKind::try_from(lease.kind) {
        Ok(proto::LeaseKind::Credit) => LeaseKind::Credit,
        Ok(proto::LeaseKind::Reservation) => LeaseKind::Reservation,
        Ok(proto::LeaseKind::Unspecified) | Err(_) => return Err(wrong("lease.kind", none)),
    };
    let Ok(rank) = u16::try_from(said.dp_rank) else {
        return Err(wrong("dp_rank", "is past sixteen bits"));
    };
    if lease.id == 0 || said.worker_id == 0 {
        let field = if lease.id == 0 {
            "lease.id"
        } else {
            "worker_id"
        };
        return Err(wrong(field, "is 0, which names none"));
    }
    if said.request_id.len() > MAX_REQUEST_ID {
        return Err(wrong("request_id", "is longer than a request's id"));
    }
    let id = LeaseId(lease.id);
    let Some(side) = side.filter(|_| !lifecycle::own(id)) else {
        return Ok(None);
    };
    let term = id.0 >> LeaseId::MINTED_UNDER;
    if lease.term != term {
        return Err(wrong(
            "lease.term",
            "is not the term its id was minted under",
        ));
    }
    let mirror = side == Side::Single && said.chosen;
    let session = if mirror {
        Session::NONE
    } else {
        Session::from_raw(lease.session_key)
    };
    Ok(Some(Asserted {
        lease: Lease {
            id,
            kind,
            side,
            booked: WorkerId(said.worker_id),
            session,
            tokens: lease.tokens,
            ..Lease::default()
        },
        worker_key: said.worker_key,
        request: fingerprint(&said.request_id),
        term,
        rank,
        dispatched: said.dispatched,
        chosen: side == Side::Decode && said.chosen && !said.dispatched,
        mirror,
    }))
}

fn joined(sides: &[Asserted]) -> Result<(), Status> {
    for lease in sides.chunk_by(|one, next| one.lease.id == next.lease.id) {
        let wrong = |field: &str, why: &str| {
            let id = lease.first().map_or(0, |side| side.lease.id.0);
            Status::invalid_argument(format!(
                "{PAGE_NAMED}.leases[].lease.{field} of the lease {id} {why}"
            ))
        };
        let single = |side: &Asserted| side.lease.side == Side::Single;
        if lease.len() > 1 && lease.iter().any(single) {
            if lease.iter().all(single) {
                let id = lease.first().map_or(0, |side| side.lease.id.0);
                return Err(Status::invalid_argument(format!(
                    "{PAGE_NAMED}.leases[].chosen of the lease {id} is stated both true and false"
                )));
            }
            return Err(wrong("side", "names a single's lease and a pair's side"));
        }
        if let [prefill, decode] = lease {
            if prefill.lease.kind != decode.lease.kind {
                return Err(wrong("kind", "differs between its two sides"));
            }
        }
    }
    Ok(())
}

type Dated = (u64, u64);

impl Asserted {
    fn record(
        &self,
        gateway: GatewayId,
        (generation, issued_micros): Dated,
        now: Instant,
    ) -> LeaseRecord {
        let mut targets = Targets::new();
        targets.push(Target {
            id: self.lease.booked,
            dp_rank: self.rank,
            ..Target::default()
        });
        LeaseRecord {
            lease: Lease {
                generation,
                issued_micros,
                ..self.lease
            },
            gateway,
            request: self.request,
            target: self.lease.booked,
            picked: PickRecord::of(&targets)
                .as_restored()
                .with_mirror(self.mirror),
            decode: None,
            untold: false,
            term: self.term,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        }
    }

    fn ended_prefill(&self, gateway: GatewayId, dated: Dated, now: Instant) -> LeaseRecord {
        let record = self.record(gateway, dated, now);
        LeaseRecord {
            lease: Lease {
                side: Side::Prefill,
                booked: WorkerId(0),
                session: Session::NONE,
                tokens: 0,
                ..record.lease
            },
            target: WorkerId(0),
            picked: PickRecord::default(),
            state: LeaseState::Completed,
            ..record
        }
    }

    fn decode(&self) -> DecodeSide {
        let mut targets = Targets::new();
        targets.push(Target {
            pair: Some(Pair {
                decode_id: self.lease.booked,
                decode_dp_rank: self.rank,
                ..Pair::default()
            }),
            ..Target::default()
        });
        let state = if self.chosen {
            LeaseState::Chosen
        } else {
            LeaseState::ISSUED
        };
        DecodeSide {
            target: self.lease.booked,
            picked: PickRecord::of_decodes(&targets).as_restored(),
            session: self.lease.session,
            session_verdict: SessionVerdict::None,
            state,
            tokens: self.lease.tokens,
            target_index: 0,
            untold: false,
        }
    }
}

/// A decode side listed alone is of a pair whose prefill ended at its gateway; a pair whose decode
/// is dispatched ahead of its prefill is restored as well, as parallel dispatch sends so.
fn stated(
    sides: &[Asserted],
    gateway: GatewayId,
    dated: Dated,
    now: Instant,
) -> Option<(Sides, [bool; 2])> {
    let (record, decode, sent) = match sides {
        [single] if single.lease.side == Side::Single => {
            let record = single.record(gateway, dated, now);
            (record, None, [single.dispatched, false])
        }
        [decode] if decode.lease.side == Side::Decode => {
            let record = decode.ended_prefill(gateway, dated, now);
            (record, Some(decode), [false, decode.dispatched])
        }
        [prefill, decode] => {
            let record = prefill.record(gateway, dated, now);
            let sent = [prefill.dispatched, decode.dispatched];
            (record, Some(decode), sent)
        }
        _ => return None,
    };
    let page = Sides {
        record: LeaseRecord {
            decode: decode.map(|_| DecodeMark),
            ..record
        },
        decode: decode.map(Asserted::decode),
    };
    Some((page, sent))
}

/// A side that waits is left to its deadline, so an answer in flight while the gateway listed its
/// leases is not ended; call this ahead of the restore. With `states_all` the gateway's tickets
/// leave first, as in [`release_held`]. An id listed as the other kind, copy or live, is released
/// and taken out of `pages`, so no restore lays it: the answer counts such ids.
pub(crate) fn release_unlisted(
    store: &MemoryStore,
    hand: &Hand,
    pages: &mut Pages,
    states_all: bool,
    replaced: impl Fn() -> bool,
) -> usize {
    if states_all {
        store.with_snapshot(|world| world.front().let_go_unless(hand.gateway(), &replaced));
    }
    let pairs = states_all || pages.lists_pairs();
    let mut mismatched = Vec::new();
    for (lease, side, mirror) in store.dispatched_sides(hand.gateway(), pairs) {
        if pages.lists(lease, side, mirror) {
            continue;
        }
        if replaced() {
            break;
        }
        if pages.lists(lease, None, !mirror) {
            mismatched.push(lease.0);
        }
        store.hand(hand, lease, Said::Released(side, ReleaseReason::Expired));
    }
    if !mismatched.is_empty() {
        mismatched.sort_unstable();
        mismatched.dedup();
        pages
            .sides
            .retain(|side| mismatched.binary_search(&side.lease.id.0).is_err());
    }
    mismatched.len()
}

pub(crate) const fn holds_nothing(hello: &proto::Hello, protocol: u32) -> bool {
    protocol >= PAGED_FROM && hello.resume && hello.lease_count == 0 && hello.pin_count == 0
}

/// The gateway's tickets leave first: a release frees room for the first tickets, and with the gone
/// process's tickets on file that room would stand booked for nobody.
pub(crate) fn release_held(store: &MemoryStore, hand: &Hand, replaced: impl Fn() -> bool) {
    store.with_snapshot(|world| world.front().let_go_unless(hand.gateway(), &replaced));
    for (lease, side, _) in store.dispatched_sides(hand.gateway(), true) {
        if replaced() {
            return;
        }
        store.hand(hand, lease, Said::Released(side, ReleaseReason::Expired));
    }
}

/// A side the page says was dispatched is handed its dispatch in the step that lays its lease: a
/// pair's prefill first when dispatched, then its decode.
pub(crate) fn restore(
    store: &MemoryStore,
    hand: &Hand,
    listed: impl Fn(WorkerId, u16) -> bool,
    step: &[Asserted],
    now: Instant,
) -> u32 {
    let gateway = hand.gateway();
    let dated = store.with_snapshot(|world| (world.spec().generation(), world.micros(now)));
    let stands = |side: &Asserted| listed(side.lease.booked, side.rank);
    let mut restored = 0_u32;
    for lease in step.chunk_by(|one, next| one.lease.id == next.lease.id) {
        let Some((page, sent)) =
            stated(lease, gateway, dated, now).filter(|_| lease.iter().all(stands))
        else {
            continue;
        };
        let (id, pair) = (page.record.lease.id, page.decode.is_some());
        let laid = store.remember(page, sent, now);
        if let Listed::Sent(places, since) = laid {
            let own = if pair { Side::Prefill } else { Side::Single };
            for ((side, place), since) in [own, Side::Decode].into_iter().zip(places).zip(since) {
                let Some(target_index) = place else {
                    continue;
                };
                let dispatch = Dispatch {
                    target_index,
                    side,
                    since_decision_micros: since,
                };
                store.hand(hand, id, Said::Dispatched(dispatch, now));
            }
        }
        if laid != Listed::Refused {
            let sides = u32::try_from(lease.len()).unwrap_or(u32::MAX);
            restored = restored.saturating_add(sides);
        }
    }
    restored
}

/// A key's own rule is not known until a decision reads it, so a key of a longer rule can be
/// forgotten early.
fn pins_end(engine: &Engine) -> Option<(Option<u64>, u64)> {
    let bindings = (0..).map_while(|at| engine.binding_at(at));
    let rules = bindings.filter_map(|binding| binding.sessions.as_ref());
    rules
        .map(|rule| (rule.ttl_micros, rule.sweep_micros))
        .min_by_key(|&(idle, sweep)| (idle.unwrap_or(u64::MAX), sweep))
}

/// A pin stated at the field's most (49.7 days) has an unknown age: it is not restored where a rule
/// states an idle time, and restored where none does.
pub(crate) fn restore_pins(
    store: &MemoryStore,
    listed: impl Fn(WorkerId, u16) -> bool,
    step: &[Pinned],
    now: Instant,
) -> u32 {
    store.with_snapshot(|world| {
        let engine = world.spec().engine();
        let Some(ends) = pins_end(engine) else {
            return 0;
        };
        let (table, now_micros) = (engine.sessions(), world.micros(now));
        let stands = |pin: &&Pinned| {
            if pin.idle_ms == u32::MAX && ends.0.is_some() {
                return false;
            }
            let (key, idle) = (Session::from_raw(pin.key), u64::from(pin.idle_ms) * 1_000);
            listed(pin.worker, pin.rank) && table.restored(key, pin.worker, idle, now_micros, ends)
        };
        u32::try_from(step.iter().filter(stands).count()).unwrap_or(u32::MAX)
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/hello_pages/tests.rs"]
pub(crate) mod tests;
