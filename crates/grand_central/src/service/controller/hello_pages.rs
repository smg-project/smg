//! The pages of a `Hello` (`docs/design-controller.md`, "On main, call by call"): the leases and
//! pins a gateway still holds, sent behind its `Hello` and ahead of its `Welcome`. A controller
//! that took the lead holds none of the leases an earlier leader issued, and learns the gateway's
//! requests in flight here.
//!
//! A gateway sends pages where its `Hello` counts a lease or a pin and the session speaks protocol
//! 3 ([`Pages::counted`]). The session reads them until one says `last`, each whole ahead of any
//! write ([`Pages::page`]): one that reads wrong ends the session by its field's path, and nothing
//! is restored. Then [`release_unlisted`] releases, by its rules, dispatched sides the pages omit
//! ([`release_held`] where the `Hello` states it holds nothing), [`Pages::follow_keys`] reads a
//! worker this replica does not list by its key, [`restore`] lays the leases
//! ([`MemoryStore::remember`] holds how a lease returns) and [`restore_pins`] hands the pins to
//! [`SessionTable::restored`]. The `Welcome` counts what stands behind the restore.
//!
//! A restored record is made of what the wire carries:
//! - its pick is the one target the page names, at index 0; each side of a pair is made of its own
//!   assertion;
//! - it bears the restore's instant and the generation in force at it: `age_ms` is not read;
//! - it states no session verdict, so the session table hears nothing of it (no pin returns through
//!   a restored lease), and it reads as one its profile was told of;
//! - it states no canary and no word of a prefill's row, so a decode call on a pair laid from one
//!   takes no worker, and the pair keeps the decode its first decision chose.
//!
//! [`SessionTable::restored`]: crate::engine::sticky_sessions::SessionTable::restored

use std::{
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Arc,
    },
    time::Instant,
};

use rustc_hash::FxHashMap;
use tonic::Status;

use super::{decide, lifecycle};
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

/// The leases a `Hello` counts at most, and the pins: twice what a gateway's decide streams hold
/// unanswered at once. No store bounds leases, so the session does: 6.5 MiB of them, 2 MiB of pins.
pub(crate) const LEASES_MAX: u32 = 2 * decide::MAX_STREAMS * decide::WINDOW;

// A link lists its leases up to the bound the two sides hold alike.
const _: () = assert!(LEASES_MAX == HELLO_LEASES);

/// The leases one step of a restore lays ([`Pages::steps`]) and the pins one step hands the session
/// table ([`Pages::pin_steps`]): the session lets its thread go between two steps.
const STEP: usize = 512;

/// What the pages of the `Hello`s this replica welcomed listed, counted at each `Welcome` for
/// a scrape: the leases that stand restored and the rest, then the pins.
#[derive(Clone, Debug, Default)]
pub(crate) struct RestoreCounts(Arc<[[AtomicU64; 2]; 2]>);

impl RestoreCounts {
    /// Counts one `Hello`: the leases and pins its pages `listed`, and those that stand `restored`.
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

/// One pin a page states that this build restores: a key that is not 0
/// on a worker that is not 0, at a rank a worker's row can state.
/// `model` is not read: a session's value holds its model already.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pinned {
    key: u64,
    worker: WorkerId,
    /// The fingerprint of the worker's registration key, as the page
    /// states it: 0 for none.
    worker_key: u64,
    idle_ms: u32,
    rank: u16,
}

impl Pinned {
    /// The pin `said`, and `None` for one that names no key, no worker or
    /// a rank past sixteen bits: it is read and not restored, and ends no session.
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

/// One side of a lease a page asserts, read whole: what its record takes.
/// A single's lease is its one side.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asserted {
    /// The side as the wire carries it, booking the worker the page names.
    lease: Lease,
    /// The fingerprint of that worker's registration key, as the page
    /// states it: 0 for none.
    worker_key: u64,
    request: u64,
    /// The term the lease's id was minted under.
    term: u64,
    rank: u16,
    dispatched: bool,
    /// A pair's decode side that stands chosen: its page says so, and
    /// states no dispatch of it.
    chosen: bool,
}

/// Where a side stands among the listed sides of one id: a single's lease
/// or a pair's prefill, then the pair's decode.
const fn place(side: Side) -> u8 {
    match side {
        Side::Single => 0,
        Side::Prefill => 1,
        Side::Decode | Side::Encode => 2,
    }
}

/// What a gateway's pages say, kept until the last of them.
#[derive(Debug)]
pub(crate) struct Pages {
    /// The leases and the pins the `Hello` counts: no page lists past
    /// either.
    counted: (u32, u32),
    /// The leases and the pins the pages listed so far.
    listed: (u32, u32),
    /// The listed sides this build restores; once the last page is read, by their ids (a pair's
    /// prefill ahead of its decode), one of each side of a lease.
    sides: Vec<Asserted>,
    /// The listed pins this build restores, one a key once the last page
    /// is read: the one that idled the shortest time.
    pins: Vec<Pinned>,
    last: bool,
}

impl Pages {
    /// The pages `hello` announces on a session of `protocol`. `None`
    /// where the session takes none: one of an older protocol, and one
    /// whose `Hello` counts neither a lease nor a pin.
    ///
    /// # Errors
    ///
    /// The `Hello` counts more leases than [`LEASES_MAX`], or more pins.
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

    /// Whether the last page was read.
    pub(crate) const fn whole(&self) -> bool {
        self.last
    }

    /// How many leases the pages listed, restored or not.
    pub(crate) const fn leases(&self) -> u32 {
        self.listed.0
    }

    /// How many pins the pages listed, restored or not.
    pub(crate) const fn pins(&self) -> u32 {
        self.listed.1
    }

    /// Reads one page whole. The page's vetoes are not read: a gateway's
    /// vetoes ride its `Hello`. The last page joins the sides listed under
    /// one id ([`joined`]).
    ///
    /// # Errors
    ///
    /// The page lists past the `Hello`'s counts, lists nothing and is not
    /// the last, or holds an assertion that reads wrong: nothing of it is
    /// kept. So too where the sides the pages list under one id are no
    /// lease's: the last page says so. Each such status is
    /// `INVALID_ARGUMENT` in words that begin with the page's name
    /// ([`PAGE_NAMED`]): a link tells a refusal of its pages by them.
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
            let stands = |side: &Asserted| (side.lease.id.0, place(side.lease.side));
            self.sides.sort_unstable_by_key(stands);
            self.sides.dedup_by_key(|side| stands(side));
            joined(&self.sides)?;
            // Of a key's pins the one that idled the shortest time leads.
            self.pins.sort_unstable_by_key(|pin| (pin.key, pin.idle_ms));
            self.pins.dedup_by_key(|pin| pin.key);
        }
        Ok(())
    }

    /// The listed leases this build restores, a step of them at a time:
    /// [`STEP`] sides, and one more where the step would part a pair's two.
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

    /// Whether the pages list `side` of the lease `id`, and with no side
    /// whether they list the lease at all.
    fn lists(&self, id: LeaseId, side: Option<Side>) -> bool {
        let from = self
            .sides
            .partition_point(|listed| listed.lease.id.0 < id.0);
        let listed = self.sides.iter().skip(from);
        let mut listed = listed.take_while(|listed| listed.lease.id == id);
        listed.any(|listed| side.is_none_or(|side| listed.lease.side == side))
    }

    /// Whether a page lists a side of a pair this build restores: its
    /// gateway's build lists pairs.
    fn lists_pairs(&self) -> bool {
        let pair = |listed: &Asserted| listed.lease.side != Side::Single;
        self.sides.iter().any(pair)
    }

    /// The listed pins this build restores, a step of them at a time.
    pub(crate) fn pin_steps(&self) -> impl Iterator<Item = &[Pinned]> {
        self.pins.chunks(STEP)
    }

    /// Reads each listed side and pin on a worker `store` does not list as on the member its stated
    /// key names, ahead of the restore: the id its page names becomes that member's. The member is
    /// the one whose registration key has the stated fingerprint, where one member's key has it and
    /// no second ([`MemoryStore::keyed`]). A side or a pin keeps its id where `store` lists it,
    /// where its page states no key, and where its key names no member or two. A controller that
    /// numbered its workers anew, or where a worker was registered again, lists the worker under
    /// another id. A pin follows its key whatever the member's registration states now.
    ///
    /// A step of [`STEP`] rows a call, the sides and then the pins, from where `read` stands: the
    /// answer is whether the step was whole, and the session lets its thread go between two calls.
    /// The keys are walked once a hello, and only where a stated key is read.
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

/// Where a hello's key pass stands between two steps
/// ([`Pages::follow_keys`]): the rows it read, and the member under each
/// key's fingerprint from the first stated key it read on.
#[derive(Debug, Default)]
pub(crate) struct KeysRead {
    rows: usize,
    members: Option<FxHashMap<u64, Option<WorkerId>>>,
}

/// The member under the fingerprint of each key of `keyed`, and none under
/// a fingerprint that the keys of two members share.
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

/// One assertion of a page, read whole: `at` is its place in the page's list. `None` for a lease
/// this build reads and does not restore: an encode's, one under a gateway's own id, and a single's
/// stated chosen. `chosen` is not read of a pair's prefill: the side stands as its page says it was
/// sent or waits, so its pair does not read as one whose prefill ended, and the inverse rule finds
/// the side listed.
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
    let (single, decode) = (side == Some(Side::Single), side == Some(Side::Decode));
    let Some(side) = side.filter(|_| !(single && said.chosen) && !lifecycle::own(id)) else {
        return Ok(None);
    };
    let term = id.0 >> LeaseId::MINTED_UNDER;
    if lease.term != term {
        return Err(wrong(
            "lease.term",
            "is not the term its id was minted under",
        ));
    }
    Ok(Some(Asserted {
        lease: Lease {
            id,
            kind,
            side,
            booked: WorkerId(said.worker_id),
            session: Session::from_raw(lease.session_key),
            tokens: lease.tokens,
            ..Lease::default()
        },
        worker_key: said.worker_key,
        request: fingerprint(&said.request_id),
        term,
        rank,
        dispatched: said.dispatched,
        // The word is read only where the page states no dispatch.
        chosen: decode && said.chosen && !said.dispatched,
    }))
}

/// Tests the sides listed under each id, as the last page leaves them (by id, a pair's prefill
/// ahead of its decode, each side once): a single's lease stands alone under its id, and a pair's
/// two sides are of one kind. A side listed alone passes; [`stated`] says what its restore makes of
/// it.
///
/// # Errors
///
/// `INVALID_ARGUMENT` by the field's path, in words that begin with the
/// page's name, for an id that names a single's lease and a pair's side,
/// and for a pair whose sides state two kinds.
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

/// What a restore dates a record by: the generation in force at it, and
/// its instant on the decision clock.
type Dated = (u64, u64);

impl Asserted {
    /// The record the store remembers of the lease for `gateway`, a
    /// single's or a pair's prefill side: issued at `now`, which is
    /// `issued_micros` on the decision clock, under `generation`, on the
    /// one target the page names.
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
            picked: PickRecord::of(&targets),
            decode: None,
            untold: false,
            term: self.term,
            issued_at: now,
            dispatch_deadline: now + DISPATCH_TTL,
            state: LeaseState::ISSUED,
        }
    }

    /// The record of a pair whose prefill ended at its gateway, made of
    /// this decode side's assertion: the lease's id, kind, term and
    /// request, dated as [`Self::record`] dates one. It names no prefill
    /// worker and no session of that side, and stands completed: it books
    /// nothing, and no word of the lease is told under it.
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

    /// The decode side the store remembers of a pair's lease: on the one
    /// decode the page names, chosen where the page says so and waiting
    /// for its dispatch otherwise. It states no session verdict, as the
    /// record does not.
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
            picked: PickRecord::of_decodes(&targets),
            session: self.lease.session,
            session_verdict: SessionVerdict::None,
            state,
            tokens: self.lease.tokens,
            target_index: 0,
            untold: false,
        }
    }
}

/// What the store is handed of one listed lease: both its parts as `sides` (its assertions) state
/// them, and which dispatches they state, the record's own side's first. A decode side listed
/// alone is of a pair whose prefill ended at its gateway ([`Asserted::ended_prefill`]). `None` for
/// a lease read and not restored: a prefill listed alone (a record with no side beside it is no
/// pair's), and a decode stated dispatched beside a prefill that waits (no host sends a pair so).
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
        [prefill, decode] if prefill.dispatched || !decode.dispatched => {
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

/// The inverse rule: releases as expired, through `hand`, each side of a lease of the hand's
/// gateway that stands dispatched on file and that `pages` do not list (one that waits is left to
/// its deadline, so an answer in flight while the gateway listed its leases is not ended). A
/// single's lease goes whole; a pair's side goes alone, and only where the gateway's build lists
/// pairs: a page lists a side of a pair, or `states_all` (`Hello.resume`) says the `Hello` and its
/// pages state all it holds; else the pages can be an older build's. Asked ahead of the restore,
/// so no lease the restore files is read here.
///
/// `replaced` (a newer session of the gateway took this one's place) is asked behind the read of
/// the file and ahead of each release; once it answers yes, nothing more is released. A lease the
/// newer session dispatched is in the read only where that session took the place first, so no
/// release here ends such a lease, which these pages cannot list.
pub(crate) fn release_unlisted(
    store: &MemoryStore,
    hand: &Hand,
    pages: &Pages,
    states_all: bool,
    replaced: impl Fn() -> bool,
) {
    let pairs = states_all || pages.lists_pairs();
    for (lease, side) in store.dispatched_sides(hand.gateway(), pairs) {
        if pages.lists(lease, side) {
            continue;
        }
        if replaced() {
            return;
        }
        store.hand(hand, lease, Said::Released(side, ReleaseReason::Expired));
    }
}

/// Whether `hello`, on a session of `protocol`, states that its gateway
/// holds nothing: it says that it states all the gateway holds
/// (`Hello.resume`), and counts neither a lease nor a pin. A gateway says
/// that word only where no request of it waits on a ticket either, and a
/// `Hello` counts no ticket. A session of an older protocol counts none
/// of either, so its `Hello` states no such thing, whatever word it says.
pub(crate) const fn holds_nothing(hello: &proto::Hello, protocol: u32) -> bool {
    protocol >= PAGED_FROM && hello.resume && hello.lease_count == 0 && hello.pin_count == 0
}

/// Lets go what the store holds of the hand's gateway behind a `Hello` that states it holds nothing
/// ([`holds_nothing`]), as a process that started again under its name holds none. The gateway's
/// tickets leave the engine's file first, each counted as its host's give-up. Then each side of its
/// leases that stands dispatched on file is released as expired through `hand`, a pair's sides too;
/// one that waits for its dispatch is left to its deadline. The order matters: a release frees room
/// for the first tickets in order, and with the gone process's tickets still on file that room
/// would stand booked for nobody until their turns ended as abandoned.
///
/// `replaced` (as for [`release_unlisted`]) is asked behind each read of a file and ahead of what
/// that read lets go; once it answers yes, nothing more goes. A ticket the newer session's ask
/// took, or a lease it dispatched, is in a read only where that session took the place first, so
/// nothing of the newer session ends here.
pub(crate) fn release_held(store: &MemoryStore, hand: &Hand, replaced: impl Fn() -> bool) {
    store.with_snapshot(|world| world.front().let_go_unless(hand.gateway(), &replaced));
    for (lease, side) in store.dispatched_sides(hand.gateway(), true) {
        if replaced() {
            return;
        }
        store.hand(hand, lease, Said::Released(side, ReleaseReason::Expired));
    }
}

/// Restores one step of a gateway's listed leases at `now`, through `hand`, and answers how many of
/// their listed sides stand: on file already, or laid among the leases their files remember
/// ([`MemoryStore::remember`]). Not restored: a lease with a side on a worker that does not stand
/// at its rank, as `listed` answers, and one the store refuses, such as a remembered lease whose
/// pick holds no target the page names. A lease on file whose pick holds none stays and counts.
///
/// A side the page says was dispatched is handed its dispatch in the step that lays its lease, at
/// the place its page's target holds in the pick its file knows: a pair's prefill first, which
/// files the pair, then its decode. Until then a laid lease is held outside the bound of what its
/// file remembers, so no later lay lets it go first. One on file that still waits is handed the
/// same dispatch, since its gateway sent the request, and takes a whole new dispatch deadline: no
/// pass ends it into a place first.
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
        if let Listed::Sent(places) = laid {
            let own = if pair { Side::Prefill } else { Side::Single };
            for (side, place) in [own, Side::Decode].into_iter().zip(places) {
                let Some(target_index) = place else {
                    continue;
                };
                let dispatch = Dispatch {
                    target_index,
                    side,
                    ..Dispatch::default()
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

/// The idle time and the sweep interval a restored pin ends by under
/// `engine`'s document: those of the sessions rule whose idle time is the
/// shortest, and no idle time where no rule states one. `None` where no
/// binding has a sessions rule. A key's own rule is not known until a
/// decision reads it, so a key of a longer rule can be forgotten early.
fn pins_end(engine: &Engine) -> Option<(Option<u64>, u64)> {
    let bindings = (0..).map_while(|at| engine.binding_at(at));
    let rules = bindings.filter_map(|binding| binding.sessions.as_ref());
    rules
        .map(|rule| (rule.ttl_micros, rule.sweep_micros))
        .min_by_key(|&(idle, sweep)| (idle.unwrap_or(u64::MAX), sweep))
}

/// Hands one step of a gateway's listed pins to the session table at `now`, and answers how many
/// stand: written there, or held already on the worker the page names ([`SessionTable::restored`]).
/// Not restored: a pin on a worker that does not stand at its rank, as `listed` answers, one past
/// the end the document's rules give it ([`pins_end`]), one of a key a full table has no room for,
/// and any pin under a document whose bindings name no sessions rule (no decision reads the table).
/// A pin's last request is dated `idle_ms` before `now`: it can stand longer by its pages' time.
///
/// A pin stated at the field's most (49.7 days) idled that long or longer, and its age is not
/// known. Where a rule states an idle time it is not restored, as it could stand past its rule's
/// end; where none does, the pin has no end whatever its age, and is restored.
///
/// [`SessionTable::restored`]: crate::engine::sticky_sessions::SessionTable::restored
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
