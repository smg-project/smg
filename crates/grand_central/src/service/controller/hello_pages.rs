//! The pages of a `Hello` (design 4.3 and 5.2): the leases a gateway still
//! holds, said behind its `Hello` and ahead of its `Welcome`. A controller
//! that took the lead holds none of the leases an earlier leader issued,
//! and learns the gateway's requests in flight here.
//!
//! A gateway sends pages where its `Hello` counts a lease or a pin and the
//! session speaks protocol 3 ([`Pages::counted`]). The session reads them
//! until one says `last`. Each page is read whole ahead of any write
//! ([`Pages::page`]): one that reads wrong ends the session by its field's
//! path, and nothing is restored. The `Welcome` counts what stands behind
//! the restore ([`restore`]).
//!
//! **Which leases.** A single's lease under a controller's id, on a worker
//! this replica lists at the rank the page names. A side of a pair, a
//! chosen side, an encode's lease and a lease under a gateway's own id are
//! read and not restored: no door of the store files one from a page yet.
//! Of two assertions of one lease, one stands.
//!
//! **How a lease returns.** A listed lease that is on file stays as its
//! file holds it, and the engine hears nothing of it: a gateway that says
//! `Hello` again to the leader that issued its leases changes none. But
//! one that still waits on file, where its page says it was dispatched, is
//! handed that dispatch: its gateway sent the request. A lease that is
//! not on file is laid among the leases its file remembers
//! ([`MemoryStore::remember`]), and one the file remembers already stays
//! as it remembers it.
//!
//! Where the page says the lease was dispatched, the session's hand then
//! says that dispatch, at the place the page's worker and rank hold in the
//! pick the file knows. The lease is filed by the road of a dispatch said
//! late: it books that worker's count, and the engine hears its issue
//! ahead of the dispatch ([`lease_words`](super::lease_words)). A
//! remembered pick that holds no such target restores nothing, and a lease
//! on file whose pick holds none stays as held and is counted. Until the
//! dispatch is applied, the file holds the lease outside the bound of what
//! it remembers.
//!
//! A lease listed while it waits for its dispatch is filed by its own
//! `Dispatched` frame, inside the two bounds of what a file remembers. A
//! leader that did not issue it holds the one target its page names as the
//! first of its pick: a frame at index 0 files it, and one at another
//! index files nothing.
//!
//! **What a page does not say.** The record is made of what the wire
//! carries. Its pick is the one target the page names, at index 0. It
//! bears the restore's instant and the generation in force at it:
//! `age_ms` is not read, and an issue is dated where its store files it.
//! It states no session verdict, so the session table hears nothing of it,
//! and it reads as one its profile was told of.
//!
//! **What the pages omit.** Of the gateway's single leases on file that no
//! page lists, each that stands dispatched is released as expired, by the
//! session's hand, and its engine is told. One that waits for its dispatch
//! is left to its deadline: an answer in flight to the gateway while it
//! listed its leases is not ended under it. A pair's lease stays: no page
//! of this build can list one.
//!
//! **Which pins.** A pin of a key that is not 0, on a worker this replica
//! lists at the rank the page names. Any other is read and not restored,
//! and no pin's field ends the session. `model` is not read: a session's
//! value holds its model already. Of two pins of one key in a hello's
//! pages, the one that idled the shorter time stands.
//!
//! **How a pin returns.** No pin returns through a restored lease: its
//! record states no session verdict, and the session table hears nothing
//! of it. Behind the leases the session table takes each pin by its own
//! door ([`SessionTable::restored`]): the key's requests went to that
//! worker, the last one `idle_ms` ago. A life of the key that a decision
//! of this replica began stands over the page's pin, and so does a claim.
//! Of two pins stated for a key, in two hellos, the one of the later
//! request stands.
//!
//! A key's own rule is not known until a decision reads it. So a restored
//! pin ends as a key of the shortest idle time among the sessions rules of
//! the document in force does ([`pins_end`]): at that rule's first sweep
//! at or after the end of its idle time, counted from its last request.
//! That request is dated `idle_ms` before the read of the last page, so a
//! pin can stand longer by the time its pages took. A key of a longer rule
//! can be forgotten early. Where no rule states an idle time the pin has
//! no end, as a read under such a rule leaves it. Under a document with no
//! sessions rule no pin is restored: no decision reads the table.
//!
//! A pin stated at the field's most, 49.7 days, idled that long or longer.
//! Its age is not known, so it is restored only where no rule states an
//! idle time ([`restore_pins`]).
//!
//! A request older than the replica's clock is dated at the clock's start,
//! so the snapshot's `idle_ms` of such a pin reads the clock's age, a lower
//! bound, until a decision reads the key. Of two such pins of a key, in
//! two hellos under one document, the one whose end is later stands: both
//! ends are counted by one rule there.
//!
//! [`SessionTable::restored`]: crate::engine::sticky_sessions::SessionTable::restored

use std::time::Instant;

use tonic::Status;

use super::{decide, lifecycle};
use crate::{
    engine::{
        decision::{Target, Targets},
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
    store::{GatewayId, Hand, LeaseRecord, LeaseState, Listed, MemoryStore, PickRecord},
    tracking::lease::{Dispatch, Lease, LeaseId, LeaseKind, ReleaseReason, Said, DISPATCH_TTL},
};

/// The leases a `Hello` counts at most: twice the decisions a gateway's
/// decide streams hold unanswered at once. No store bounds a gateway's
/// leases, so the bound is the session's own: the assertions are kept
/// until the last page, 6 MiB of them at the bound. A `Hello` counts as
/// many pins at most, kept as long: 1.5 MiB of them at the bound.
pub(crate) const LEASES_MAX: u32 = 2 * decide::MAX_STREAMS * decide::WINDOW;

// A link lists its leases up to the bound the two sides hold alike.
const _: () = assert!(LEASES_MAX == HELLO_LEASES);

/// The leases one step of a restore lays ([`Pages::steps`]), and the pins
/// one step hands the session table ([`Pages::pin_steps`]): the session
/// lets its thread go between two steps.
const STEP: usize = 512;

/// One pin a page states that this build restores: a key that is not 0
/// on a worker that is not 0, at a rank a worker's row can state.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pinned {
    key: u64,
    worker: WorkerId,
    idle_ms: u32,
    rank: u16,
}

impl Pinned {
    /// The pin `said`, and `None` for one that names no key, no worker or
    /// a rank past sixteen bits: it is read and not restored.
    fn of(said: &proto::Pin) -> Option<Self> {
        let rank = u16::try_from(said.dp_rank).ok()?;
        (said.key != 0 && said.worker_id != 0).then_some(Self {
            key: said.key,
            worker: WorkerId(said.worker_id),
            idle_ms: said.idle_ms,
            rank,
        })
    }
}

/// One single's lease a page asserts, read whole: what its record takes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asserted {
    /// The lease as the wire carries it, booking the worker the page names.
    lease: Lease,
    request: u64,
    /// The term the lease's id was minted under.
    term: u64,
    rank: u16,
    dispatched: bool,
}

/// What a gateway's pages say, kept until the last of them.
#[derive(Debug)]
pub(crate) struct Pages {
    /// The leases and the pins the `Hello` counts: no page lists past
    /// either.
    counted: (u32, u32),
    /// The leases and the pins the pages listed so far.
    listed: (u32, u32),
    /// The listed leases this build restores, by their ids once the last
    /// page is read.
    singles: Vec<Asserted>,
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
            singles: Vec::new(),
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
    /// vetoes ride its `Hello`.
    ///
    /// # Errors
    ///
    /// The page lists past the `Hello`'s counts, lists nothing and is not
    /// the last, or holds an assertion that reads wrong: nothing of it is
    /// kept. Each such status is `INVALID_ARGUMENT` in words that begin
    /// with the page's name ([`PAGE_NAMED`]): a link tells a refusal of its
    /// pages by them.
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
        let mut singles = Vec::with_capacity(page.leases.len());
        for (at, said) in page.leases.iter().enumerate() {
            singles.extend(asserted(at, said)?);
        }
        self.singles.append(&mut singles);
        self.pins.extend(page.pins.iter().filter_map(Pinned::of));
        self.listed = listed;
        self.last = page.last;
        if self.last {
            self.singles
                .sort_unstable_by_key(|single| single.lease.id.0);
            self.singles.dedup_by_key(|single| single.lease.id.0);
            // Of a key's pins the one that idled the shortest time leads.
            self.pins.sort_unstable_by_key(|pin| (pin.key, pin.idle_ms));
            self.pins.dedup_by_key(|pin| pin.key);
        }
        Ok(())
    }

    /// The listed leases this build restores, a step of them at a time.
    pub(crate) fn steps(&self) -> impl Iterator<Item = &[Asserted]> {
        self.singles.chunks(STEP)
    }

    /// The listed pins this build restores, a step of them at a time.
    pub(crate) fn pin_steps(&self) -> impl Iterator<Item = &[Pinned]> {
        self.pins.chunks(STEP)
    }
}

/// One assertion of a page, read whole: `at` is its place in the page's
/// list. `None` for a lease this build reads and does not restore.
fn asserted(at: usize, said: &proto::LeaseAssertion) -> Result<Option<Asserted>, Status> {
    let wrong = |field: &str, why: &str| {
        Status::invalid_argument(format!("{PAGE_NAMED}.leases[{at}].{field} {why}"))
    };
    let none = "names none this version knows";
    let Some(lease) = said.lease.as_ref() else {
        return Err(wrong("lease", "is not stated"));
    };
    let single = match proto::Side::try_from(lease.side) {
        Ok(proto::Side::Single) => true,
        Ok(proto::Side::Prefill | proto::Side::Decode | proto::Side::Encode) => false,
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
    if !single || said.chosen || lifecycle::own(id) {
        return Ok(None);
    }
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
            booked: WorkerId(said.worker_id),
            session: Session::from_raw(lease.session_key),
            tokens: lease.tokens,
            ..Lease::default()
        },
        request: fingerprint(&said.request_id),
        term,
        rank,
        dispatched: said.dispatched,
    }))
}

impl Asserted {
    /// The record the store remembers of the lease for `gateway`: issued
    /// at `now`, which is `issued_micros` on the decision clock, under
    /// `generation`, on the one target the page names.
    fn record(
        &self,
        gateway: GatewayId,
        (generation, issued_micros): (u64, u64),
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
}

/// The inverse rule: releases, through `hand`, each single lease of the
/// hand's gateway that stands dispatched on file and that `pages` do not
/// list. Asked ahead of the restore, so no lease the restore files is
/// read here.
pub(crate) fn release_unlisted(store: &MemoryStore, hand: &Hand, pages: &Pages) {
    let listed = |lease: LeaseId| {
        let found = pages
            .singles
            .binary_search_by_key(&lease.0, |single| single.lease.id.0);
        found.is_ok()
    };
    for lease in store.dispatched_singles(hand.gateway()) {
        if !listed(lease) {
            store.hand(hand, lease, Said::Released(None, ReleaseReason::Expired));
        }
    }
}

/// Restores one step of a gateway's listed leases at `now`, through
/// `hand`, and answers how many of them stand: on file already, or laid
/// among the leases their files remember. A lease on a worker that does
/// not stand at its rank, as `listed` answers, is not restored, and
/// neither is one the store refuses.
///
/// A lease the page says was dispatched is handed its dispatch in the
/// step that lays it, at the place its page's target holds in the pick
/// its file knows ([`MemoryStore::remember`]). No later lay lets it go
/// ahead of that dispatch, however many the pages list and whoever is at
/// work at the file: a lease that is laid is held outside the bound of
/// what its file remembers. One on file that still waits is handed the
/// same dispatch, since its gateway sent the request, and takes a whole
/// new dispatch deadline at the restore: no pass ends it into a place
/// first.
pub(crate) fn restore(
    store: &MemoryStore,
    hand: &Hand,
    listed: impl Fn(WorkerId, u16) -> bool,
    step: &[Asserted],
    now: Instant,
) -> u32 {
    let gateway = hand.gateway();
    let dated = store.with_snapshot(|world| (world.spec().generation(), world.micros(now)));
    let mut restored = 0;
    for single in step {
        if !listed(single.lease.booked, single.rank) {
            continue;
        }
        let record = single.record(gateway, dated, now);
        let laid = store.remember(record, single.dispatched, now);
        if let Listed::Sent(target_index) = laid {
            let dispatch = Dispatch {
                target_index,
                ..Dispatch::default()
            };
            store.hand(hand, single.lease.id, Said::Dispatched(dispatch, now));
        }
        restored += u32::from(laid != Listed::Refused);
    }
    restored
}

/// The idle time and the sweep interval a restored pin ends by under
/// `engine`'s document: those of the sessions rule whose idle time is the
/// shortest, and no idle time where no rule states one. `None` where no
/// binding has a sessions rule.
fn pins_end(engine: &Engine) -> Option<(Option<u64>, u64)> {
    let bindings = (0..).map_while(|at| engine.binding_at(at));
    let rules = bindings.filter_map(|binding| binding.sessions.as_ref());
    rules
        .map(|rule| (rule.ttl_micros, rule.sweep_micros))
        .min_by_key(|&(idle, sweep)| (idle.unwrap_or(u64::MAX), sweep))
}

/// Hands one step of a gateway's listed pins to the session table at
/// `now`, and answers how many of them stand: written there, or held
/// already on the worker the page names ([`SessionTable::restored`]). A
/// pin on a worker that does not stand at its rank, as `listed` answers,
/// is not restored. Neither is one past the end the document's rules give
/// it ([`pins_end`]), one of a key a full table has no room for, or any
/// pin under a document with no sessions rule.
///
/// A pin stated at the field's most idled that long or longer: a gateway
/// states a longer time so, and its age is not known. Where a rule states
/// an idle time such a pin is not restored: dated at the field's most, it
/// could stand past its rule's end. Where no rule states one the pin has
/// no end, whatever its age, and is restored.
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
