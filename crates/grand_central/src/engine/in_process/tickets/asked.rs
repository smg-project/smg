//! The tickets a controller issued this host's requests, and the host's
//! own for a request its controller gave no answer.
//!
//! A host under a controller asks it to place each request
//! ([`InProcess::place_asked`]). Where an admission of the controller's
//! document holds the request, the answer is a queue ticket of the
//! controller's own file. A host that holds requests keeps the request on
//! that ticket ([`InProcess::asked_held`]), and the engine's calls of a
//! ticket find it here by its number. A host that holds none says so at
//! each ask (`DecideRequest.holds_requests`), and its controller issues
//! it no ticket. One that is answered a ticket all the same gives it up
//! at once, and reads the queue as it did.
//!
//! The controller keeps the order. It tells a turn on the host's session,
//! and the link's reader tells the ticket's waiter ([`Link::holds`]). The
//! host then asks again, and its frame states the ticket. The longest wait
//! runs here, on the host's clock, from the request's first answer.
//!
//! A host asks again with no turn told, too. A session that stands on the
//! link tells every waiter: a controller that took the lead holds no
//! ticket of the one before until it is asked so. An ask with no answer
//! keeps its ticket on file ([`InProcess::asked_kept`]), and its host asks
//! again behind a pause: a refusal's retry time, or a second where no
//! time was named. A ticket of the host's own whose ask found its stream
//! with no credit asks again as soon as the link has room, and behind
//! that second at the latest ([`Again::Room`]). An ask that states a
//! ticket waits for its answer as
//! long as the ticket has left ([`InProcess::asked_left`]), so a late
//! answer ends the ticket's wait. A ticket that is answered again waits
//! again, to the deadline it had.
//!
//! A ticket that ends here is given up by name (`Released.ticket`), so its
//! controller's order moves up at once. So is one that an answer ended. A
//! controller reads a stated ticket at its hold alone: an answer made
//! ahead of that step left the ticket on its file. A queue under another
//! number is the hold's own answer, and the ticket it takes the place of
//! leaves this file with no word.
//!
//! A request whose first ask gets no answer is not placed by its host
//! where the host's own document holds its band: only a controller places
//! such a request. Its first frame states the band's longest wait under
//! its admission as its budget ([`InProcess::asked_first_wait`]). With no
//! answer inside its host's wait the request waits on a ticket of the
//! host's own ([`InProcess::asked_own`]), filed here, and the ticket
//! keeps that ask: the link gives nothing back yet. The request's next
//! ask comes at once, states the ticket, sends no frame, and waits for
//! the first frame's answer as long as the ticket has left
//! ([`InProcess::asked_first`]). A second frame would be a new arrival
//! to its controller's limits. No controller tells the ticket's turn:
//! where the kept ask ends with nothing decided, the request asks again
//! by a new frame, as one that kept its ticket. At its end
//! its link forgets it ([`Link::forgets`]): the tickets a link remembers
//! as let go are its controller's. The host's own engine counts that
//! ticket whole, by the calls that count its own file's tickets: held at
//! its mint, one end with its wait, and in the gauge while it waits.
//! Where that engine then decides the request under `enforce`, it counts
//! no second answer of it. Neither does it behind a controller's ticket
//! that took the minted ticket's place: the file keeps that word of the
//! ticket, and of each one that takes its place in turn. A ticket of the
//! engine's own file in between hands on no such word.
//!
//! No number of a controller bears the bit of a host's own ids
//! ([`LeaseId::OWN`]), and the engine's own file counts its numbers under
//! the bit this file mints its own by ([`UNANSWERED`]). So the two files
//! share no ticket. This one stands under a lock of its own, which a
//! request takes only where it is queued, states a ticket or gets no
//! answer.

use std::{
    collections::hash_map::Entry,
    sync::{atomic::AtomicU32, Arc},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::sync::Notify;

use super::{unanswered, Terms, Wait, Waiter, CLOSED, UNANSWERED};
use crate::{
    engine::{
        decision::{Queue, ShedReason, ADMISSION, ADMISSION_CLOSED},
        framework::{
            admission::{Judged, TicketEnd},
            Engine,
        },
        in_process::{
            document::InForce,
            request::{PlaceRequest, Ticket},
            unplaced::{Turn, Unplaced},
            InProcess, WorkerLists,
        },
        view::Phase,
    },
    service::client::{wire, Link},
    tracking::{
        decision_guard::KeptAsk,
        lease::{LeaseId, ReleaseReason, DISPATCH_TTL},
    },
};

/// The hint of a refusal where the host's own document names no admission
/// for the request's model: the second every other shed of the engine's
/// own hints.
const HINT: (u16, u16) = (1, 1);

/// A ticket on file: what its host waits on, the link of the controller
/// that issued it, or that gave its request no answer, and the instant
/// its longest wait passes. Its waiter's own deadline is that instant, or
/// an earlier one where its host asks again by the clock
/// ([`InProcess::asked_kept`]).
#[derive(Debug)]
struct Held {
    waiter: Arc<Waiter>,
    link: Link,
    until: Instant,
    /// What the file keeps of a ticket it minted itself, until the
    /// ticket's one end is counted ([`Own`]).
    own: Option<Own>,
    /// Whether the ticket, a controller's, follows one the file minted
    /// itself: it took that ticket's place, or the place of a ticket that
    /// followed it. That mint counted its request `held`
    /// ([`InProcess::asked_decided`]).
    follows_own: bool,
}

/// What the file keeps of a ticket it minted itself: the admission whose
/// cap bounds the ticket and whose counts take its one end, the band of
/// its request, the instant its wait is counted from, and the end of its
/// request's first ask where the ticket keeps one ([`KeptAsk`]). The wait
/// counts from the instant that ask's frame left, and from the mint for
/// a ticket that keeps none: its request's first ask ended inside the
/// host's wait. The end leaves with the ask that waits on it
/// ([`InProcess::asked_first`]), or with the ticket: dropped, it lets
/// the ask go, and the link gives a later answer back. The host's own
/// engine counts such a ticket whole, by the calls that count its own
/// file's tickets: held at its mint ([`InProcess::asked_own`]), and one
/// end ([`ended`]).
#[derive(Debug)]
struct Own {
    admission: Arc<str>,
    band: i32,
    since: Instant,
    first: Option<Box<KeptAsk>>,
}

/// Counts the one end of a ticket the file minted itself, behind its wait
/// to `now` ([`Own`]): on the counts of its admission's name, as the
/// engine's own file counts a ticket whose load limits are gone. The end is
/// `turn` where its controller's answer took its place, `waited` behind
/// its longest wait, `closed` at the host's close, and `client` where its
/// host gave it up. No turn of the engine's own is ever its, so it is
/// never `abandoned`.
fn ended(engine: &Engine, own: &Own, end: TicketEnd, now: Instant) {
    if let Some(admitted) = engine.admitted() {
        let waited = now.saturating_duration_since(own.since);
        admitted.ticket_ended(&own.admission, own.band, end, waited);
    }
}

/// A waiter whose wait ends at `deadline` at the latest, for a ticket
/// issued a request of the seed `seed` under `terms`.
fn waiter_until(deadline: Instant, seed: u64, terms: Terms) -> Arc<Waiter> {
    Arc::new(Waiter {
        end: AtomicU32::new(0),
        wake: Notify::new(),
        deadline,
        seed,
        terms,
    })
}

/// When a request that keeps its ticket asks again, where its ask had no
/// answer ([`InProcess::asked_kept`]).
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::in_process) enum Again {
    /// At the next session's start: the ask found no session.
    Session,
    /// Behind this pause: a refusal's retry time, or the pause of an ask
    /// that named none.
    Pause(Duration),
    /// As soon as the link has room for an ask, and behind this pause at
    /// the latest: the ask found its stream with no credit, and nothing
    /// was sent. A ticket the file minted itself waits for room so
    /// ([`Link::holds_for_room`]). Its controller tells the turn of a
    /// ticket it issued, and such a ticket waits the pause.
    Room(Duration),
}

/// The tickets a controller issued this host's requests and the ones
/// the file minted itself, by number, and whether the host closed the
/// step ([`InProcess::close_admission`]).
#[derive(Debug, Default)]
pub(super) struct AskedTickets {
    file: Mutex<File>,
}

#[derive(Debug, Default)]
struct File {
    held: FxHashMap<u64, Held>,
    closed: bool,
    /// How many tickets the file minted itself
    /// ([`InProcess::asked_own`]).
    minted: u64,
    /// How many of them wait, by the admission whose cap bounds them:
    /// the count its gauge reads beside the engine's own file's
    /// ([`InProcess::asked_waiting`]).
    own: FxHashMap<Arc<str>, u32>,
}

impl File {
    /// Takes the ticket of number `id` off the file.
    fn leave(&mut self, id: u64) -> Option<Held> {
        let held = self.held.remove(&id)?;
        uncount(&mut self.own, &held);
        Some(held)
    }
}

/// Takes `ticket` off the count of its admission's tickets that the file
/// minted itself, where it is one of them whose end is not counted yet.
fn uncount(own: &mut FxHashMap<Arc<str>, u32>, ticket: &Held) {
    let Some(minted) = &ticket.own else {
        return;
    };
    if let Some(count) = own.get_mut(&minted.admission) {
        *count -= 1;
        if *count == 0 {
            own.remove(&minted.admission);
        }
    }
}

/// Whether `id` is a number of this file: one a controller minted, or one
/// the file minted itself.
const fn asked(id: u64) -> bool {
    wired(id) || id & UNANSWERED != 0
}

/// Whether `id` is a number a controller mints: never 0, and never under
/// the bit of a host's own ids. A word of such a ticket crosses the wire,
/// and a word of the host's own does not.
const fn wired(id: u64) -> bool {
    id != 0 && id & LeaseId::OWN == 0
}

/// Gives up the ticket of number `id` over `link`, which no request of
/// this host waits on: by name, as abandoned. The link remembers the
/// ticket as let go, so a turn that crosses the word takes no place among
/// the turns it keeps ([`Link::lets_go`]).
fn gone(link: &Link, id: u64) {
    link.lets_go(id);
    link.queue_frame(wire::ticket_released(id, ReleaseReason::Abandoned));
}

/// Lets the ticket of number `id` go at `link`, which files no waiter
/// under it from here. The link remembers a controller's ticket as let
/// go, since a turn can cross the word that ends it ([`Link::lets_go`]).
/// It forgets one the file minted itself ([`Link::forgets`]): no
/// controller tells that ticket's turn, so its number takes no place
/// among the tickets the link remembers.
fn let_go(link: &Link, id: u64) {
    if wired(id) {
        link.lets_go(id);
    } else {
        link.forgets(id);
    }
}

/// The ticket a request states to its host's own engine in the place of
/// `stated`, a controller's ticket that followed one the file minted
/// itself ([`Held::follows_own`]). It bears a number of that mint which
/// names no ticket, and the wait `stated` states. The mint counted the
/// request `held`: by the number that engine counts no second answer of
/// it under `enforce`, as of a request that states the minted ticket.
const fn counted_at_mint(stated: Ticket) -> Ticket {
    Ticket {
        id: LeaseId::OWN | UNANSWERED,
        max_wait_micros: stated.max_wait_micros,
    }
}

impl InProcess {
    /// What the host reads of `queue`, the ticket its controller answered
    /// `request` over `link`.
    ///
    /// A host that holds requests is answered the ticket
    /// ([`Unplaced::Held`]), filed here with the link's reader told of it.
    /// The ticket waits what the queue states is left, from this call. A
    /// number that takes the place of the ticket the request stated waits
    /// no longer than that one had left: a request's wait runs from its
    /// first answer. Where the stated ticket is one the file minted
    /// itself, or followed one, the file keeps that word of the number
    /// ([`Held::follows_own`]).
    ///
    /// A ticket answered again keeps its file and its longest wait, and
    /// waits again: its host is handed a new waiter where the one on file
    /// ended at a turn, or was to end by the clock for an ask
    /// ([`Self::asked_kept`]). One that still waits for its turn keeps
    /// its waiter.
    ///
    /// A host that holds none says so at each ask, and a controller that
    /// reads the word issues it no ticket. A ticket it is answered all
    /// the same is given up by name, and the host reads
    /// [`Unplaced::Queued`], as before the word. So is the ticket of a
    /// host behind its close given up, which reads the close's shed with
    /// its retry hint. The hint is drawn by the request's seed from the
    /// range of the host's own document: that of the admission its
    /// bindings name for the request's model.
    #[cold]
    pub(in crate::engine::in_process) fn asked_held(
        &self,
        link: &Link,
        request: &PlaceRequest<'_>,
        queue: &Queue,
    ) -> Unplaced {
        let (id, seed) = (queue.ticket, queue.trace.seed);
        if !wired(id) {
            return Unplaced::Queued;
        }
        let document = self.in_force();
        let engine = document.spec.engine();
        if !engine.host_holds() {
            gone(link, id);
            return Unplaced::Queued;
        }
        let phase = match request.lists {
            WorkerLists::Single(_) => Phase::Single,
            _ => Phase::Prefill,
        };
        let named = engine.admission_for(request.model, phase);
        let said = named.and_then(|(admission, ..)| engine.admitted()?.hold_of(admission));
        let terms = Terms {
            retry_after: said.map_or(HINT, |(_, hold)| hold.retry_after_s),
            ..Terms::default()
        };
        let mut file = self.tickets.asked.file.lock();
        if file.closed {
            drop(file);
            gone(link, id);
            // The close's shed is this host's own answer, and is counted
            // as one.
            self.count_shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED);
            return Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: ADMISSION_CLOSED,
                retry_after_secs: terms.hint(seed),
                side: None,
            };
        }
        // The ticket the request stated, where the answer names another:
        // its controller's file left it at the ask.
        let stated = request.ticket.filter(|stated| stated.id != id);
        // The queue's ticket follows one the file minted itself where
        // the stated ticket is one by its number, or followed one. A
        // stated ticket of the engine's own file hands on no word: its
        // request counts as any request on that file's tickets.
        let mut follows_own = stated.is_some_and(|stated| unanswered(stated.id));
        let first = stated.and_then(|stated| {
            let held = file.leave(stated.id)?;
            let_go(&held.link, stated.id);
            // A ticket of the host's own ends here as at a turn: its
            // controller's ticket takes its place, and the host's own
            // hold is over.
            if let Some(own) = &held.own {
                ended(engine, own, TicketEnd::Turn, Instant::now());
            }
            follows_own |= held.follows_own;
            Some(held.until)
        });
        match file.held.entry(id) {
            // Answered again: a waiter that ended, or that was to end by
            // the clock, gives way to a new one, to the same deadline.
            Entry::Occupied(mut on_file) => {
                let held = on_file.get_mut();
                held.follows_own |= follows_own;
                if held.waiter.read().is_some() || held.waiter.deadline < held.until {
                    held.waiter = waiter_until(held.until, seed, terms);
                    held.link.holds(id, &held.waiter);
                }
            }
            Entry::Vacant(free) => {
                let left = Instant::now() + Duration::from_micros(queue.max_wait_micros.into());
                let until = first.map_or(left, |first| first.min(left));
                let waiter = waiter_until(until, seed, terms);
                link.holds(id, &waiter);
                let link = link.clone();
                free.insert(Held {
                    waiter,
                    link,
                    until,
                    own: None,
                    follows_own,
                });
            }
        }
        Unplaced::Held(Ticket {
            id,
            max_wait_micros: queue.max_wait_micros,
        })
    }

    /// Keeps the ticket of number `id` on file, where the ask that stated
    /// it had no answer: its controller may hold it still, and its host
    /// asks again with it. The answer is the ticket with the wait it has
    /// left, for a host that waits on it again ([`InProcess::turn`]). Its
    /// longest wait runs on, from the request's first answer.
    ///
    /// That wait ends as a turn does where a session stands on the
    /// ticket's link, and as `again` says behind this call. Behind a
    /// pause: the refusal's retry time, or the pause of an ask that named
    /// none. At the next session, where the ask found none: at once where
    /// one stands by now, which told the waiters it found. As soon as the
    /// link has room, where the ask of a ticket this file minted found
    /// its stream with no credit ([`Link::holds_for_room`]), and behind
    /// that word's pause at the latest. A turn that the link kept for the
    /// ticket ends it at once too ([`Link::holds`]): one told since the
    /// wait before this one ended.
    ///
    /// Beside the ticket stands the name of its admission, where this file
    /// minted the ticket itself ([`Own`]): the placing call names the
    /// scheduler's `refusal` block by that name, as the mint did, so a
    /// request that no binding of the document takes keeps the block of
    /// the admission that holds it. A controller's ticket states no name:
    /// its answer named no admission.
    ///
    /// `None` for a ticket that is on file no more, for one of the
    /// engine's own file, and behind the close: the host's engine decides
    /// such a request.
    pub(in crate::engine::in_process) fn asked_kept(
        &self,
        id: u64,
        again: Again,
    ) -> Option<(Ticket, Option<Arc<str>>)> {
        if !asked(id) {
            return None;
        }
        let (pause, room) = match again {
            Again::Session => (None, false),
            Again::Pause(pause) => (Some(pause), false),
            // Its controller tells the turn of a ticket it issued.
            Again::Room(pause) => (Some(pause), !wired(id)),
        };
        let now = Instant::now();
        let (waiter, link, left, minted_under) = {
            let mut file = self.tickets.asked.file.lock();
            if file.closed {
                return None;
            }
            let held = file.held.get_mut(&id)?;
            let minted_under = held.own.as_ref().map(|own| Arc::clone(&own.admission));
            let paused = pause.and_then(|pause| now.checked_add(pause));
            let ends = paused.map_or(held.until, |paused| paused.min(held.until));
            held.waiter = waiter_until(ends, held.waiter.seed, held.waiter.terms);
            if room {
                held.link.holds_for_room(id, &held.waiter);
            } else {
                held.link.holds(id, &held.waiter);
            }
            let left = held.until.saturating_duration_since(now);
            let (waiter, link) = (Arc::clone(&held.waiter), held.link.clone());
            (waiter, link, left, minted_under)
        };
        // The ask found no session. One that stood since told the
        // waiters it found, and not this one.
        if pause.is_none() && link.stands() {
            waiter.turned();
        }
        let ticket = Ticket {
            id,
            max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
        };
        Some((ticket, minted_under))
    }

    /// The host's own ticket for `request`, whose first ask got no answer
    /// over `link`: `None` where this host places the request itself.
    ///
    /// Only a controller places a request of a band its admission holds.
    /// A host that holds requests knows such a band by its own document:
    /// the admission that every binding of the request's model names, in
    /// `enforce`, for the request's band. No load limit is read, and none
    /// is made: the ticket reads the admission's own table, as
    /// [`Self::asked_holding`] does. Under a controller the host hears no
    /// load report, and its counts are one gateway's. The model's load
    /// limits are made where the host's own engine decides a request of
    /// the model.
    ///
    /// The request waits on a ticket this file mints ([`UNANSWERED`]), its
    /// band's longest wait at most. `first` is the end of the
    /// request's first ask, where no answer came inside its host's wait
    /// and the ask is out still: the ticket keeps it, and its wait counts
    /// from the instant that ask's frame left. The ticket holds the ask
    /// to that wait, so the link takes no answer for it behind the
    /// ticket's wait, and a ticket with nothing left at this mint keeps
    /// no ask. The request's next ask
    /// then comes at once and waits on that end, with no frame
    /// ([`Self::asked_first`]). With no such end the wait counts from
    /// this call, and no controller tells the ticket's turn: it asks
    /// again as a request that kept its ticket does, as `again` says
    /// ([`Self::asked_kept`]), and its frame states no ticket. An ask
    /// that found its stream with no credit is made again as soon as the
    /// link has room ([`Again::Room`]). The
    /// admission's cap bounds how many of the admission's requests wait
    /// so. Behind the host's close the request reads the close's shed.
    /// A request that is shed here lets its first ask go.
    ///
    /// A band that an entry of the admission's hold names reads the
    /// entry's own words here too: its ticket waits the entry's longest
    /// wait, and the entry's cap bounds how many requests of its bands
    /// wait so, beside the admission's cap over every band.
    ///
    /// The host's own engine counts the ticket whole, by the calls that
    /// count its own file's tickets. Among the requests it is `held` at
    /// this mint, and `full`, `band-full` or `closed` where it is shed here.
    /// Among the tickets it has one end, with its wait ([`Own`],
    /// [`ended`]). The gauge reads the count the cap bounds
    /// ([`Self::asked_waiting`]). Its controller counts the request once
    /// a frame: again where a new frame leaves.
    ///
    /// The ticket and the shed at a cap are the host's own answers, so
    /// each names the scheduler's `refusal` block of that admission in
    /// the cell that the request lends
    /// ([`PlaceRequest::refusal_block_kept`]), as where the host's own
    /// engine files a request: for the wait that runs out, and for the
    /// full queue. The close's shed is no refusal of the scheduler's, and
    /// names none. A later ask that keeps the ticket names the block
    /// again, off the document in force at that call and by the name of
    /// the admission that the ticket keeps (the asked placing call says
    /// it, behind [`Self::asked_kept`]).
    ///
    /// A host that holds no request decides by itself. So does one whose
    /// document names no such admission for the model, or names it by
    /// some of the model's bindings alone: a request's own binding is
    /// found by its decision. A request asked again behind a send that
    /// failed is held no second time, and neither is one its host states
    /// as asked again at one attempt ([`PlaceRequest::asked_again`]).
    #[cold]
    pub(in crate::engine::in_process) fn asked_own(
        &self,
        link: &Link,
        request: &PlaceRequest<'_>,
        again: Again,
        first: Option<Box<KeptAsk>>,
    ) -> Option<Unplaced> {
        let document = self.in_force();
        // The request in the band that the document's `tenants` cut it
        // to: the ticket is held, counted and kept in that band.
        let own = self.under(&document);
        let cut = own.cuts_bands().then(|| own.cut_copy(request, false));
        let (stated, request) = (request, cut.as_ref().unwrap_or(request));
        let (admission, longest) = Self::asked_holding(&document, request)?;
        let admitted = document.spec.engine().admitted()?;
        // The admission's own table says all the ticket reads: its name,
        // its cap and its retry range, beside the longest wait found
        // above. Load limits made here would count no worker, since no
        // list is asked for them, and nothing would read them.
        let (name, hold) = admitted.hold_of(admission)?;
        let terms = Terms {
            queue_timeout: longest,
            queue_size: hold.queue_size,
            retry_after: hold.retry_after_s,
        };
        // The scheduler's `refusal` block of that admission, in the cell
        // that the request lends: said where this mint holds the request,
        // and where it sheds it at a cap.
        let told = move || super::super::refusal::told_scheduler(own, stated, name);
        // The host answers the request itself from here: its first
        // decision of it, where a cut of its band is counted.
        own.count_cut(stated, request.priority);
        // The ticket's wait counts from its request's first frame where
        // it keeps that ask. It holds the ask to that wait here, at its
        // mint: the spec in force may hold a request no longer than the
        // frame stated. A ticket with nothing left keeps no ask.
        let since = first.as_ref().map_or_else(Instant::now, |kept| kept.left());
        let until = since + longest;
        let left = until.saturating_duration_since(Instant::now());
        let mut first = first.filter(|_| !left.is_zero());
        if let Some(kept) = first.as_mut() {
            kept.held_to(left);
        }
        let mut file = self.tickets.asked.file.lock();
        file.minted += 1;
        let seed = file.minted;
        let waiting = file.own.get(name).copied().unwrap_or(0);
        // An entry of the admission's hold that names the band bounds
        // the tickets of its own bands that the file minted itself: they
        // are counted here, up to the entry's cap, and none is counted
        // while the admission's own tickets are fewer than that. A band
        // that no entry names counts none. The admission's cap bounds
        // them over every band.
        let own = hold.entries.of_band(request.priority);
        let full_entry = own.is_some_and(|entry| {
            let cap = usize::from(entry.queue_size);
            let theirs = |mine: &&Own| entry.names(mine.band) && *mine.admission == *name;
            let minted = file.held.values().filter_map(|held| held.own.as_ref());
            waiting >= u32::from(entry.queue_size) && minted.filter(theirs).take(cap).count() >= cap
        });
        // One refusal under either cap. The count says which refused: the
        // admission's, or the entry's own while the admission's had room.
        let refused = if file.closed {
            Some((Judged::Closed, ShedReason::PolicyDeclined, ADMISSION_CLOSED))
        } else if waiting >= u32::from(terms.queue_size) {
            Some((Judged::Full, ShedReason::FlowLimit, ADMISSION))
        } else if full_entry {
            Some((Judged::BandFull, ShedReason::FlowLimit, ADMISSION))
        } else {
            None
        };
        if let Some((judged, reason, emptied_by)) = refused {
            drop(file);
            admitted.judged(admission, request.priority, judged);
            // The host refuses its own ticket here: the shed is its own
            // answer, and is counted as one.
            self.count_shed(reason, emptied_by);
            // A full queue is the scheduler's refusal; the close is not.
            if emptied_by == ADMISSION {
                told();
            }
            return Some(Unplaced::Shed {
                reason,
                emptied_by,
                retry_after_secs: terms.hint(seed),
                side: None,
            });
        }
        let id = LeaseId::OWN | UNANSWERED | seed;
        // The ask that waits on a kept end comes at once.
        let again = if first.is_some() {
            Again::Pause(Duration::ZERO)
        } else {
            again
        };
        let name: Arc<str> = Arc::from(name);
        *file.own.entry(Arc::clone(&name)).or_default() += 1;
        let held = Held {
            waiter: waiter_until(until, seed, terms),
            link: link.clone(),
            until,
            own: Some(Own {
                admission: name,
                band: request.priority,
                since,
                first,
            }),
            follows_own: false,
        };
        file.held.insert(id, held);
        drop(file);
        admitted.judged(admission, request.priority, Judged::Held);
        // For the refusal that the ticket's wait may end in.
        told();
        let wait = longest.as_micros();
        let ticket = Ticket {
            id,
            max_wait_micros: u32::try_from(wait).unwrap_or(u32::MAX),
        };
        // The request asks again as one that kept its ticket. Behind a
        // close that came since, its wait reads the close.
        let kept = self.asked_kept(id, again);
        Some(Unplaced::Held(kept.map_or(ticket, |(kept, _)| kept)))
    }

    /// The admission that holds `request` for its controller alone under
    /// `document` ([`Self::asked_own`]), by its place there: the one that
    /// every binding of the request's model names, in `enforce`, for the
    /// request's band, under a host that holds requests. Beside it, the
    /// longest wait of the request's band there: the admission's, or the
    /// one that an entry of its hold states for the band. `None` where
    /// this host places the request itself.
    /// A band outside the one range that the document's admissions hold
    /// leaves ahead of its model's bindings. The document alone is read:
    /// no load limit is made, and no lock taken.
    fn asked_holding(document: &InForce, request: &PlaceRequest<'_>) -> Option<(usize, Duration)> {
        let engine = document.spec.engine();
        let asked = request.attempt != 0 || request.asked_again;
        if asked || !engine.host_holds() || !document.holds_band(request.priority) {
            return None;
        }
        let phase = match request.lists {
            WorkerLists::Single(_) => Phase::Single,
            _ => Phase::Prefill,
        };
        let (admission, every, _) = engine.admission_for(request.model, phase)?;
        let wait = engine.admitted()?.held_wait(admission, request.priority)?;
        every.then_some((admission, wait))
    }

    /// The budget the first frame of `request` states, where the host's
    /// own document holds the request's band ([`Self::asked_own`]): its
    /// band's longest wait. Only its controller places such a
    /// request, and the frame's answer is the request's for that long:
    /// the host's own ticket keeps the ask behind the host's wait
    /// ([`Self::asked_first`]). A second frame would be a new arrival to
    /// that controller's limits. `None` for any other request, whose
    /// frame states its host's wait.
    ///
    /// Read at each first ask under a document that may hold a request
    /// so, and out of line: under any other document a first ask pays one
    /// test for it ([`Self::holds_own`]).
    #[inline(never)]
    pub(in crate::engine::in_process) fn asked_first_wait(
        &self,
        request: &PlaceRequest<'_>,
    ) -> Option<Duration> {
        let document = self.in_force();
        // The request's band as the document's `tenants` cut it.
        let own = self.under(&document);
        let cut = own.cuts_bands().then(|| own.cut_copy(request, false));
        let (_, wait) = Self::asked_holding(&document, cut.as_ref().unwrap_or(request))?;
        Some(wait)
    }

    /// The ticket of number `id` ended at this host, where the number is
    /// this file's: it leaves the file, and the link tells no turn of it
    /// from here. Under `said` it is given up by name too, by that reason:
    /// its controller may still hold it. With none no word is owed of it:
    /// the close gave it up, or it ends with a queue the host declines,
    /// whose own word is said ([`Self::asked_declined`]). A ticket the
    /// close ended was given up there, and is said no second time, and
    /// one the file minted itself is said to no controller. The answer
    /// is whether the number is this file's: a ticket of the engine's
    /// own file is none of this file's.
    ///
    /// One the file minted itself is counted here, once: as `client`
    /// under `said`, since its host gave it up, and as `turn` with none,
    /// since its controller's queue took its place. One the close ended
    /// was counted there, and one that ends with its request's decision
    /// is counted as `turn` under its word ([`Self::asked_decided`]).
    pub(in crate::engine::in_process) fn asked_ended(
        &self,
        id: u64,
        said: Option<ReleaseReason>,
    ) -> bool {
        let end = if said.is_some() {
            TicketEnd::Client
        } else {
            TicketEnd::Turn
        };
        self.asked_ended_as(id, said, end).is_some()
    }

    /// [`Self::asked_ended`] for a ticket that ends with its request's
    /// decision: an answer that is no queue took its place, or no later
    /// ask mends its ask and its host's own engine decides. It is given
    /// up by name, as abandoned. One the file minted itself is counted as
    /// `turn`: its hold is over and its request goes on, and no client
    /// left. The request states the ticket still, and by its number the
    /// host's engine counts no second answer of it under `enforce`.
    ///
    /// A controller's ticket that followed one the file minted itself
    /// bears no such number. The answer is the ticket its request states
    /// to the host's engine in the place of `stated` ([`counted_at_mint`]).
    /// `None` for any other ticket: its request states it as it is.
    pub(in crate::engine::in_process) fn asked_decided(&self, stated: Ticket) -> Option<Ticket> {
        let said = Some(ReleaseReason::Abandoned);
        let follows_own = self.asked_ended_as(stated.id, said, TicketEnd::Turn)?;
        follows_own.then(|| counted_at_mint(stated))
    }

    /// [`Self::asked_ended`], where a ticket the file minted itself is
    /// counted by `end`. Its wait runs to this call ([`Own`]), and to its
    /// longest wait where that wait ended it. `None` for a number that is
    /// not this file's. Else the answer is whether the ticket left the
    /// file here as one that followed a ticket the file minted itself.
    fn asked_ended_as(&self, id: u64, said: Option<ReleaseReason>, end: TicketEnd) -> Option<bool> {
        if !asked(id) {
            return None;
        }
        let held = self.tickets.asked.file.lock().leave(id);
        let follows_own = held.as_ref().is_some_and(|held| held.follows_own);
        if let Some(held) = held {
            let_go(&held.link, id);
            let closed = matches!(held.waiter.read(), Some(Wait::Closed { .. }));
            if let Some(reason) = said.filter(|_| !closed && wired(id)) {
                held.link.queue_frame(wire::ticket_released(id, reason));
            }
            if let Some(mine) = &held.own {
                let at = if end == TicketEnd::Waited {
                    held.until
                } else {
                    Instant::now()
                };
                ended(self.in_force().spec.engine(), mine, end, at);
            }
        }
        Some(follows_own)
    }

    /// The host's own engine declines the request that its controller
    /// queued under `queue` over `link`: an encode request whose columns
    /// turned across the wait ([`InProcess::place_asked`]). No request of
    /// the host waits on the queue's ticket, so it is given up by name.
    /// The ticket `stated` in the ask leaves the file with it: that word
    /// names it, or the queue took its place at the controller. A number
    /// no controller mints names no ticket, and nothing is said of it.
    ///
    /// The request states that ticket to the host's engine as it is,
    /// whatever ticket it followed. An encode request with items takes no
    /// step of an admission under `enforce` there
    /// ([`unleased`](crate::engine::in_process::admitted::unleased)), so
    /// that engine counts no answer of it. One with no item is not
    /// declined so.
    #[cold]
    pub(in crate::engine::in_process) fn asked_declined(
        &self,
        link: &Link,
        stated: Option<Ticket>,
        queue: &Queue,
    ) {
        if let Some(stated) = stated {
            self.asked_ended(stated.id, None);
        }
        if wired(queue.ticket) {
            gone(link, queue.ticket);
        }
    }

    /// `waiting`, the engine's own file's tickets that wait now by
    /// admission, with the ones this file minted itself added: an
    /// admission's two counts are one gauge. Each is the count the
    /// admission's cap is held against in its file. A scrape's read, under
    /// the file's lock.
    pub(in crate::engine::in_process) fn asked_waiting(
        &self,
        mut waiting: Vec<(Arc<str>, u32)>,
    ) -> Vec<(Arc<str>, u32)> {
        let file = self.tickets.asked.file.lock();
        for (name, count) in &file.own {
            match waiting.iter_mut().find(|(known, _)| **known == **name) {
                Some((_, sum)) => *sum += count,
                None => waiting.push((Arc::clone(name), *count)),
            }
        }
        waiting
    }

    /// The wait the ticket of number `id` has left on this host's clock,
    /// where it is on file here: the ask that states it waits no shorter
    /// ([`InProcess::place_asked`]). The file is read by the number alone,
    /// whatever bit it bears.
    pub(in crate::engine::in_process) fn asked_left(&self, id: u64) -> Option<Duration> {
        let until = self.tickets.asked.file.lock().held.get(&id)?.until;
        Some(until.saturating_duration_since(Instant::now()))
    }

    /// The end of its request's first ask that the ticket of number `id`
    /// keeps ([`Self::asked_own`]), taken off the file: the ask that
    /// states the ticket waits on it, and sends no frame. `None` for a
    /// ticket that keeps none: a controller's, which pays one test here,
    /// one minted behind a refusal, and one whose kept ask was waited on
    /// already.
    pub(in crate::engine::in_process) fn asked_first(&self, id: u64) -> Option<Box<KeptAsk>> {
        if wired(id) {
            return None;
        }
        let mut file = self.tickets.asked.file.lock();
        file.held.get_mut(&id)?.own.as_mut()?.first.take()
    }

    /// What the host of the ticket of number `id` waits on, where the
    /// number is this file's and the ticket is on file.
    pub(in crate::engine::in_process) fn asked_waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        if !asked(id) {
            return None;
        }
        let file = self.tickets.asked.file.lock();
        file.held.get(&id).map(|held| Arc::clone(&held.waiter))
    }

    /// The end of [`InProcess::turn`] for a ticket of this file, whose
    /// host's wait on `waiter` ended as `ended`. `None` for a ticket of
    /// the engine's own file. At its turn the ticket stays on file: the
    /// ask that follows states it, and that ask's answer ends it. A wait
    /// that ended by the clock ahead of the ticket's longest one ended
    /// for an ask ([`Self::asked_kept`]): it reads as a turn, and its
    /// waiter is told so. Where its longest wait passes it is given up by
    /// name, and so it is where the wait is dropped: the guard of that
    /// wait gives it up. The close gave it up already: it leaves the file
    /// where its host reads that end. A ticket the file minted itself
    /// waits by the same rule, and no word of it is said to a controller.
    pub(super) fn asked_turned(&self, id: u64, waiter: &Waiter, ended: Wait) -> Option<Turn> {
        if !asked(id) {
            return None;
        }
        Some(match ended {
            Wait::Now => Turn::Now,
            Wait::Closed { retry_after_secs } => {
                self.asked_ended(id, None);
                Turn::Closed { retry_after_secs }
            }
            Wait::Late => {
                // A wait that ended ahead of the ticket's longest one
                // ended for an ask.
                let again = {
                    let file = self.tickets.asked.file.lock();
                    let on_file = file.held.get(&id);
                    on_file.is_some_and(|held| waiter.deadline < held.until)
                };
                if again {
                    waiter.turned();
                    return Some(Turn::Now);
                }
                // One the file minted itself is counted as `waited` here.
                self.asked_ended_as(id, Some(ReleaseReason::Abandoned), TicketEnd::Waited);
                Turn::Waited {
                    retry_after_secs: waiter.hint(),
                }
            }
        })
    }

    /// [`InProcess::close_admission`] for this file's tickets. Each that
    /// waits ends with its retry hint, and one a controller issued is
    /// given up by name.
    /// It stays on file until its host reads that end
    /// ([`Self::asked_turned`]), or until the upkeep drops it. One whose
    /// turn came stands, as in the engine's own file: its host asks again,
    /// or gives it up. A queue a controller answers from here on is given
    /// up at once ([`Self::asked_held`]). The answer is how many tickets
    /// this call ended.
    ///
    /// The close is the one end of every ticket the file minted itself,
    /// one that waits and one between two waits: each is counted as
    /// `closed` here, once, and the gauge lets it go. What ends it on
    /// the file later counts nothing more.
    pub(super) fn asked_closed(&self) -> usize {
        let now = Instant::now();
        let mut minted = Vec::new();
        let closed: Vec<(u64, Arc<Waiter>, Link)> = {
            let mut file = self.tickets.asked.file.lock();
            file.closed = true;
            let File { held, own, .. } = &mut *file;
            for ticket in held.values_mut() {
                uncount(own, ticket);
                minted.extend(ticket.own.take());
            }
            let waits = |(id, held): (&u64, &Held)| {
                let waiting = held.waiter.read().is_none();
                waiting.then(|| (*id, Arc::clone(&held.waiter), held.link.clone()))
            };
            held.iter().filter_map(waits).collect()
        };
        let count = closed.len();
        for (id, waiter, link) in closed {
            let_go(&link, id);
            waiter.end(CLOSED | u32::from(waiter.hint()) << 8);
            if wired(id) {
                link.queue_frame(wire::ticket_released(id, ReleaseReason::Abandoned));
            }
        }
        if !minted.is_empty() {
            let document = self.in_force();
            for mine in &minted {
                ended(document.spec.engine(), mine, TicketEnd::Closed, now);
            }
        }
        count
    }

    /// The upkeep's pass over this file's tickets. One that nobody waited
    /// on leaves the file a lease's dispatch deadline behind its longest
    /// wait, whatever its waiter's own deadline. Its controller's own
    /// pass ends it by the same bound, so no word is said of it. One the
    /// file minted itself leaves by the same bound, and is counted as
    /// `waited`, behind its longest wait: nobody gave it up.
    pub(in crate::engine::in_process) fn asked_swept(&self, now: Instant) {
        let mut minted = Vec::new();
        {
            let mut file = self.tickets.asked.file.lock();
            let File { held, own, .. } = &mut *file;
            held.retain(|&id, ticket| {
                let stale = now.saturating_duration_since(ticket.until) >= DISPATCH_TTL;
                if stale {
                    let_go(&ticket.link, id);
                    uncount(own, ticket);
                    let until = ticket.until;
                    minted.extend(ticket.own.take().map(|mine| (mine, until)));
                }
                !stale
            });
        }
        if !minted.is_empty() {
            let document = self.in_force();
            for (mine, until) in &minted {
                ended(document.spec.engine(), mine, TicketEnd::Waited, *until);
            }
        }
    }
}
