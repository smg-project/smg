//! The pages of a `Hello` (`docs/design-controller.md`, "On main, call
//! by call"): the leases a gateway still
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
//! **Which leases.** A single's lease and a pair's under a controller's
//! id, each side on a worker this replica lists at the rank its page
//! names. An encode's lease, a single's lease stated chosen and a lease
//! under a gateway's own id are read and not restored: no door of the
//! store files one from a page yet. Of two assertions of one side of a
//! lease, one stands.
//!
//! **A worker named by its key.** A side and a pin name their worker by
//! its id, and state the fingerprint of its registration key beside it. An
//! id this replica lists stands, and its key is not read. Under an id it
//! does not list, the worker is the member whose key has that fingerprint
//! ([`Pages::follow_keys`]). A controller that numbered its workers anew
//! lists each under another id, and so does one where a worker was
//! registered again. Every rule here then reads that member: the rank, a
//! pair whole or not at all, a lease on file, a remembered pick, a pin
//! under the document's rules. A key that names no member names none, and
//! neither does a fingerprint the keys of two members share: such a side
//! or pin stays on a worker this replica does not list. A pin follows its
//! key whatever the member's registration states now.
//!
//! **A pair's lease.** Its sides are two assertions under one id, joined
//! once the last page is read ([`Pages::page`]). Both listed, the lease
//! returns as a single's does, a side at a time: the prefill's dispatch
//! files it, and the decode's follows where its page states one. A decode
//! side stated chosen stands chosen, and the word is not read of a
//! prefill. A decode side listed alone is one whose prefill ended at its
//! gateway: the lease is laid with that side ended, under a record that
//! names no prefill worker, and the decode's own dispatch files it. A
//! prefill listed alone is read and not restored, and so is a decode
//! stated dispatched beside a prefill that waits: no host sends a pair so.
//! A page states no canary and no word of a prefill's row. So a decode call
//! on a pair laid from one takes no worker, whichever decided the pair
//! first, and the pair keeps the decode its first decision chose.
//!
//! **How a lease returns.** A listed lease that is on file stays as its
//! file holds it, and the engine hears nothing of it: a gateway that says
//! `Hello` again to the leader that issued its leases changes none. But
//! one that still waits on file, where its page says it was dispatched, is
//! handed that dispatch: its gateway sent the request. So is a pair's side
//! the dispatch deadline ended beside its other side in flight, which the
//! dispatch takes up again. A lease that is not on file is laid among the
//! leases its file remembers ([`MemoryStore::remember`]), and one the file
//! remembers already stays as it remembers it. One word of the pages
//! stands over a remembered pair: its prefill that still waits reads ended
//! where they list its decode alone, so the decode's dispatch files it.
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
//! and it reads as one its profile was told of. Each side of a pair is
//! made so, of its own assertion.
//!
//! **What the pages omit.** Of the gateway's single leases on file that no
//! page lists, each that stands dispatched is released as expired, by the
//! session's hand, and its engine is told. One that waits for its dispatch
//! is left to its deadline: an answer in flight to the gateway while it
//! listed its leases is not ended under it. Where a page lists a side of a
//! pair, its gateway's build lists pairs: each dispatched side of its
//! pairs on file that no page lists is released so too, the side alone.
//! So it is where the `Hello` says that it and its pages state all its
//! gateway holds (`Hello.resume`): a build that says the word lists its
//! pairs, so pages of it that list none say that it holds none. Where no
//! page lists one and the `Hello` does not say the word, a pair's lease
//! stays: a gateway of an older build lists none.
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
//! pin ends as a key of the shortest idle time among the sessions rules
//! that the bindings of the document in force name does ([`pins_end`]): at
//! that rule's first sweep at or after the end of its idle time, counted
//! from its last request. That request is dated `idle_ms` before the read
//! of the last page, so a pin can stand longer by the time its pages took.
//! A key of a longer rule can be forgotten early. Where no rule states an
//! idle time the pin has no end, as a read under such a rule leaves it.
//! Under a document whose bindings name no sessions rule no pin is
//! restored: no decision reads the table.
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

/// The leases a `Hello` counts at most: twice the decisions a gateway's
/// decide streams hold unanswered at once. No store bounds a gateway's
/// leases, so the bound is the session's own: the assertions are kept
/// until the last page, 6.5 MiB of them at the bound. A `Hello` counts as
/// many pins at most, kept as long: 2 MiB of them at the bound.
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
    /// The fingerprint of the worker's registration key, as the page
    /// states it: 0 for none.
    worker_key: u64,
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
    /// The listed sides this build restores, by their ids once the last
    /// page is read: a pair's prefill stands ahead of its decode.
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

    /// Reads each listed side and pin on a worker `store` does not list as
    /// on the member its stated key names, ahead of the restore: the id
    /// its page names becomes that member's. The member is the one whose
    /// registration key has the stated fingerprint, where one member's key
    /// has it and no second ([`MemoryStore::keyed`]). A side or a pin
    /// keeps its id where `store` lists it, where its page states no key,
    /// and where its key names no member or two.
    ///
    /// A step of [`STEP`] rows a call, the sides and then the pins, from
    /// where `read` stands: the answer is whether the step was whole, so
    /// that rows can be left, and the session lets its thread go between
    /// two calls. One lookup of the store's members a row that states a
    /// key. The keys are walked once a hello, and only where a stated key
    /// is read: a hello whose every worker is listed hashes none.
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

/// One assertion of a page, read whole: `at` is its place in the page's
/// list. `None` for a lease this build reads and does not restore: an
/// encode's, one under a gateway's own id, and a single's lease stated
/// chosen. The word is a decode side's. Of a pair's prefill it is not
/// read: the side stands as its page says it was sent or waits, so its
/// pair does not read as one whose prefill ended, and the inverse rule
/// finds the side listed.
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

/// Tests the sides listed under each id, as the last page leaves them: by
/// their ids, a pair's prefill ahead of its decode, each side once. A
/// single's lease stands alone under its id, and a pair's two sides are of
/// one kind. A side listed alone is a lease's all the same: its restore
/// says what it makes of one ([`stated`]).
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

/// What the store is handed of one listed lease: both its parts as
/// `sides` state them, the assertions under its id, and which dispatches
/// they state, the record's own side's first and then a pair's decode
/// side's. A decode side listed alone is of a pair whose prefill ended at
/// its gateway ([`Asserted::ended_prefill`]). `None` for a lease that is
/// read and not restored: a prefill listed alone, since a record with no
/// side beside it is no pair's, and a decode stated dispatched beside a
/// prefill that waits, since no host sends a pair so.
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

/// The inverse rule: releases, through `hand`, each side of a lease of the
/// hand's gateway that stands dispatched on file and that `pages` do not
/// list. A single's lease is released whole. A pair's side is released
/// alone, and only where the gateway's build lists pairs. It does where a
/// page lists a side of a pair, and where its `Hello` says that it and its
/// pages state all the gateway holds (`states_all`, `Hello.resume`): a
/// build that says the word lists its pairs, so pages of it that list
/// none say that the gateway holds none. Pages that list none behind a
/// `Hello` without the word can be an older build's, which lists no pair
/// it holds. Asked ahead of the restore, so no lease the restore files is
/// read here.
///
/// `replaced` says whether a newer session of the gateway took the place
/// of the one whose pages these are. It is asked behind the read of the
/// file and ahead of each release, and a session that was replaced
/// releases nothing more. A lease that the newer session dispatched
/// stands in the read only where that session took the place first, so
/// no release here ends such a lease, which these pages cannot list.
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

/// Lets go what the store holds of the hand's gateway behind a `Hello`
/// that states its gateway holds nothing ([`holds_nothing`]): such a
/// gateway holds none of it, as a process that started again under its
/// name holds none.
///
/// The gateway's tickets leave the engine's file first, each counted as
/// where the gateway goes: its host's give-up. Then each side of a lease
/// of the gateway that stands dispatched on file is released through
/// `hand`, a pair's sides too. A side that waits for its dispatch is left
/// to its deadline, as the inverse rule leaves it. The order matters: a
/// release frees room, and that room goes to the first tickets of its
/// order. With the tickets of the process that is gone still on file it
/// would go to them, and stand booked for nobody until their turns ended
/// as abandoned.
///
/// `replaced` says whether a newer session of the gateway took the place
/// of the one that said the word. It is asked behind each read of a file
/// and ahead of what that read lets go, and a session that was replaced
/// lets nothing more go. A ticket that the newer session's ask took, and
/// a lease that it dispatched, stand in a read only where that session
/// took the place first, so nothing of the newer session ends here.
pub(crate) fn release_held(store: &MemoryStore, hand: &Hand, replaced: impl Fn() -> bool) {
    store.with_snapshot(|world| world.front().let_go_unless(hand.gateway(), &replaced));
    for (lease, side) in store.dispatched_sides(hand.gateway(), true) {
        if replaced() {
            return;
        }
        store.hand(hand, lease, Said::Released(side, ReleaseReason::Expired));
    }
}

/// Restores one step of a gateway's listed leases at `now`, through
/// `hand`, and answers how many of their listed sides stand: on file
/// already, or laid among the leases their files remember. A lease a side
/// of which is on a worker that does not stand at its rank, as `listed`
/// answers, is not restored, and neither is one the store refuses.
///
/// A side the page says was dispatched is handed its dispatch in the
/// step that lays its lease, at the place its page's target holds in the
/// pick its file knows ([`MemoryStore::remember`]): a pair's prefill
/// first, which files the pair, then its decode. No later lay lets the
/// lease go ahead of that dispatch, however many the pages list and
/// whoever is at work at the file: a lease that is laid is held outside
/// the bound of what its file remembers. One on file that still waits is
/// handed the same dispatch, since its gateway sent the request, and takes
/// a whole new dispatch deadline at the restore: no pass ends it into a
/// place first.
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
/// pin under a document whose bindings name no sessions rule.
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
