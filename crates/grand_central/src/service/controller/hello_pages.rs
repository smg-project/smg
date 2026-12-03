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
//! **No pin.** A page's pins are counted against the `Hello`'s and read
//! past. A session entry that a dispatch makes begins no life a decision
//! follows, so no pin returns through a restored lease either.

use std::time::Instant;

use tonic::Status;

use super::{decide, lifecycle};
use crate::{
    engine::{
        decision::{Target, Targets},
        view::{fingerprint, Session, WorkerId},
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
/// many pins at most: a pin is kept nowhere, and its bound ends the pages
/// a stream can owe.
pub(crate) const LEASES_MAX: u32 = 2 * decide::MAX_STREAMS * decide::WINDOW;

// A link lists its leases up to the bound the two sides hold alike.
const _: () = assert!(LEASES_MAX == HELLO_LEASES);

/// The leases one step of a restore lays ([`Pages::steps`]): the session
/// lets its thread go between two steps.
const STEP: usize = 512;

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
        self.listed = listed;
        self.last = page.last;
        if self.last {
            self.singles
                .sort_unstable_by_key(|single| single.lease.id.0);
            self.singles.dedup_by_key(|single| single.lease.id.0);
        }
        Ok(())
    }

    /// The listed leases this build restores, a step of them at a time.
    pub(crate) fn steps(&self) -> impl Iterator<Item = &[Asserted]> {
        self.singles.chunks(STEP)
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

#[cfg(test)]
#[path = "../../../tests/unit/service/controller/hello_pages/tests.rs"]
pub(crate) mod tests;
