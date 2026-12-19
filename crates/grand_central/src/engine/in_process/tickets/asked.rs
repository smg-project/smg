//! The tickets a controller issued this host's requests, and the host's
//! own for a request its controller gave no answer ([`InProcess::asked_own`]).
//!
//! Where an admission of the controller's document holds a request the host
//! asked it to place ([`InProcess::place_asked`]), the answer is a queue ticket
//! of the controller's file. A host that holds requests keeps the request on it
//! here ([`InProcess::asked_held`]); one that holds none says so at each ask
//! (`DecideRequest.holds_requests`), and gives up at once a ticket it is
//! answered all the same.
//!
//! The controller keeps the order: it notifies a turn on the host's session,
//! the link's reader notifies the waiter ([`Link::file_waiter`]), and the host asks
//! again with a frame that states the ticket. A session that stands on the
//! link notifies every waiter too: a controller that took the lead holds no
//! ticket of the one before until it is asked so. The longest wait runs here,
//! on the host's clock, from the request's first answer.
//!
//! A ticket that ends here is given up by name (`Released.ticket`), so the
//! controller's order moves up at once; so is one an answer ended, since a
//! controller reads a stated ticket at its hold alone. One that a queue under
//! another number replaced leaves with no word: that queue is the hold's own.
//! The host's own tickets bear [`LeaseId::OWN`] and [`UNANSWERED`]: no
//! controller's number bears the first, and the engine's own file counts
//! below the second, so the files share no ticket. A request takes this
//! file's lock only where it is queued, states a ticket or gets no answer.

use std::{
    collections::hash_map::Entry,
    sync::{
        atomic::{AtomicBool, AtomicU32},
        Arc,
    },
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

/// The refusal hint where the host's own document names no admission for the
/// request's model: the second every other shed of the engine's own hints.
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
    /// Whether this controller's ticket replaced one the file minted, or one that
    /// followed it; that mint counted its request `held` ([`InProcess::asked_decided`]).
    follows_own: bool,
    /// The block size that its request's frame stated ([`InProcess::asked_hashed`]).
    hashed: u32,
}

/// What the file keeps of a ticket it minted itself: the admission whose
/// cap bounds it and whose counts take its one end ([`ended`]), its
/// request's band, the instant its wait counts from, and the end of its
/// request's first ask where it keeps one ([`KeptAsk`]). The wait counts
/// from when that ask's frame left, or from the mint where it was given none.
/// The end leaves with the ask that waits on it ([`InProcess::asked_first`])
/// or with the ticket: dropped, it lets the ask go, and the link gives a
/// later answer back.
#[derive(Debug)]
struct Own {
    admission: Arc<str>,
    band: i32,
    since: Instant,
    first: Option<Box<KeptAsk>>,
}

/// Counts the one end of a ticket the file minted itself, with its wait to
/// `now`, on its admission's counts, as the engine's own file counts a
/// ticket whose load limits are gone. `end` is `turn` (its controller's
/// answer took its place), `waited`, `closed` or `client` (its host gave it
/// up); never `abandoned`, since no turn of the engine's own is ever its.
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
        taken: AtomicBool::new(false),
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
    /// The ask found no stream credit and sent nothing: a ticket the file minted
    /// waits for room, this pause at the latest; a controller's, its turn or the pause.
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
    /// How many of them wait, by the admission whose cap bounds them; its gauge
    /// reads this beside the engine's own file's count ([`InProcess::asked_waiting`]).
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
/// go, since a turn can cross the word that ends it ([`Link::lets_go`]),
/// and forgets one the file minted itself ([`Link::forgets`]), whose turn
/// no controller notifies.
fn let_go(link: &Link, id: u64) {
    if wired(id) {
        link.lets_go(id);
    } else {
        link.forgets(id);
    }
}

/// The ticket a request states to its host's own engine in place of `stated`, a
/// controller's ticket that followed one the file minted ([`Held::follows_own`]):
/// a number of that mint that names no ticket, with the wait `stated` states. The
/// mint counted the request `held`, so by this number that engine counts no
/// second answer of it under `enforce`.
const fn counted_at_mint(stated: Ticket) -> Ticket {
    Ticket {
        id: LeaseId::OWN | UNANSWERED,
        max_wait_micros: stated.max_wait_micros,
    }
}

impl InProcess {
    /// What the host reads of `queue`, the ticket its controller answered
    /// `request` over `link`. A host that holds requests reads
    /// [`Unplaced::Held`]: the ticket is filed with the link's reader notified,
    /// and waits what the queue states is left, but no longer than the stated
    /// ticket it replaced had left (a request's wait runs from its first
    /// answer). It is marked [`Held::follows_own`] where that stated ticket is
    /// one the file minted itself, or followed one. Answered again, it keeps its
    /// longest wait, and gets a new waiter only where the one on file ended at a
    /// turn or was to end by the clock for an ask ([`Self::asked_kept`]). A host
    /// that holds no requests gives the ticket up by name and reads
    /// [`Unplaced::Queued`]. Behind the close the ticket is given up too, and the
    /// close's shed has a retry hint from the admission named for the model.
    #[cold]
    pub(in crate::engine::in_process) fn asked_held(
        &self,
        link: &Link,
        request: &PlaceRequest<'_>,
        queue: &Queue,
        mut hashed: u32,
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
        // The queue's ticket follows a minted one where the stated ticket is one by
        // its number, or followed one. A stated ticket of the engine's own file hands
        // on no mark: its request counts as any request on that file's tickets.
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
            hashed = if hashed == 0 { held.hashed } else { hashed };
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
                    held.link.file_waiter(id, &held.waiter);
                }
            }
            Entry::Vacant(free) => {
                let left = Instant::now() + Duration::from_micros(queue.max_wait_micros.into());
                let until = first.map_or(left, |first| first.min(left));
                let waiter = waiter_until(until, seed, terms);
                link.file_waiter(id, &waiter);
                let link = link.clone();
                free.insert(Held {
                    waiter,
                    link,
                    until,
                    own: None,
                    follows_own,
                    hashed,
                });
            }
        }
        Unplaced::Held(Ticket {
            id,
            max_wait_micros: queue.max_wait_micros,
        })
    }

    /// Keeps the ticket of number `id` on file where the ask that stated it
    /// had no answer: its controller may hold it still, and its host asks
    /// again with it. Answers the ticket with the wait it has left, for a host
    /// that waits on it again ([`InProcess::turn`]); its longest wait runs on.
    /// That wait ends as a turn does where a session stands on the ticket's
    /// link, and as `again` says: behind the pause; at the next session, at
    /// once where one stands by now; or, for a ticket this file minted, as soon
    /// as the link has room ([`Link::file_waiter_for_credit`]), the pause at the latest.
    /// A turn the link kept for the ticket, notified since the wait before this
    /// one ended, ends it at once too ([`Link::file_waiter`]). `None` for a ticket no
    /// longer on file, one of the engine's own file, and behind the close: the
    /// host's engine decides such a request.
    pub(in crate::engine::in_process) fn asked_kept(
        &self,
        id: u64,
        again: Again,
    ) -> Option<Ticket> {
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
        let (waiter, link, left) = {
            let mut file = self.tickets.asked.file.lock();
            if file.closed {
                return None;
            }
            let held = file.held.get_mut(&id)?;
            let paused = pause.and_then(|pause| now.checked_add(pause));
            let ends = paused.map_or(held.until, |paused| paused.min(held.until));
            held.waiter = waiter_until(ends, held.waiter.seed, held.waiter.terms);
            if room {
                held.link.file_waiter_for_credit(id, &held.waiter);
            } else {
                held.link.file_waiter(id, &held.waiter);
            }
            let left = held.until.saturating_duration_since(now);
            (Arc::clone(&held.waiter), held.link.clone(), left)
        };
        // The ask found no session. One that stood since told the
        // waiters it found, and not this one.
        if pause.is_none() && link.stands() {
            waiter.turned();
        }
        Some(Ticket {
            id,
            max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
        })
    }

    /// The host's own ticket for `request`, whose first ask got no answer over
    /// `link`; `None` where this host places the request itself
    /// ([`Self::asked_holding`]). The ticket ([`UNANSWERED`]) waits its band's
    /// longest wait at most, from the frame of `first` (the first ask, still
    /// out) or else from this call. The admission's cap, and a hold entry's cap
    /// for the entry's bands, bound how many wait so; past either, or behind the
    /// close, the request is shed and `first` let go. A ticket with time left
    /// keeps `first`: the next ask comes at once, sends no frame and waits on it
    /// ([`Self::asked_first`]). One that keeps no ask asks again as `again` says
    /// ([`Self::asked_kept`]), since no controller notifies its turn. The host's
    /// engine counts the ticket as one of its own file's ([`Own`], [`ended`]).
    #[cold]
    pub(in crate::engine::in_process) fn asked_own(
        &self,
        link: &Link,
        request: &PlaceRequest<'_>,
        again: Again,
        first: Option<Box<KeptAsk>>,
        hashed: u32,
    ) -> Option<Unplaced> {
        let document = self.in_force();
        // The request's band as the document makes it: the ticket is
        // held, counted and kept in that band.
        let own = self.under(&document);
        let made = own.band_made(request, false);
        let (admission, longest) = Self::asked_holding(&document, request)?;
        let admitted = document.spec.engine().admitted()?;
        // The admission's own table gives all the ticket reads but its wait. Load
        // limits made here would count no worker, since no list is asked for them,
        // and nothing would read them.
        let (name, hold) = admitted.hold_of(admission)?;
        let terms = Terms {
            queue_timeout: longest,
            queue_size: hold.queue_size,
            retry_after: hold.retry_after_s,
        };
        // The scheduler's `refusal` block of that admission, in the cell
        // that the request lends: said where this mint holds the request,
        // and where it sheds it at a cap.
        let told = move || super::super::refusal::told_scheduler(own, request, name);
        // The host answers the request itself from here: its first
        // decision of it, where a cut of its band is counted.
        own.count_cut(made.as_ref());
        // The wait counts from the first ask's frame where there is one, and the
        // ticket holds that ask to the wait: the spec in force may hold a request
        // no longer than the frame stated. A ticket with nothing left keeps no ask.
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
        // A hold entry that names the band caps the minted tickets of its bands,
        // counted only once the admission's whole count reaches that cap; a band
        // no entry names has none. The admission's cap bounds every band.
        let own = hold.entries.of_band(request.band());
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
            admitted.judged(admission, request.band(), judged);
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
                band: request.band(),
                since,
                first,
            }),
            follows_own: false,
            hashed,
        };
        file.held.insert(id, held);
        drop(file);
        admitted.judged(admission, request.band(), Judged::Held);
        // For the refusal that the ticket's wait may end in.
        told();
        let wait = longest.as_micros();
        let ticket = Ticket {
            id,
            max_wait_micros: u32::try_from(wait).unwrap_or(u32::MAX),
        };
        // The request asks again as one that kept its ticket. Behind a
        // close that came since, its wait reads the close.
        Some(Unplaced::Held(self.asked_kept(id, again).unwrap_or(ticket)))
    }

    /// The admission that holds `request` for its controller alone under `document`, and its
    /// band's longest wait there (the admission's, or its hold entry's). `None` where this host
    /// places it: a request asked again (a later attempt, or [`PlaceRequest::asked_again`]), a
    /// host that holds no requests, a band outside the held range, or no admission in `enforce`
    /// for the band that every binding of the model names (only a decision finds its binding).
    fn asked_holding(document: &InForce, request: &PlaceRequest<'_>) -> Option<(usize, Duration)> {
        let engine = document.spec.engine();
        let asked = request.attempt != 0 || request.asked_again;
        if asked || !engine.host_holds() || !document.holds_band(request.band()) {
            return None;
        }
        let phase = match request.lists {
            WorkerLists::Single(_) => Phase::Single,
            _ => Phase::Prefill,
        };
        let (admission, every, _) = engine.admission_for(request.model, phase)?;
        let wait = engine.admitted()?.held_wait(admission, request.band())?;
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
        // The request's band as the document makes it.
        let own = self.under(&document);
        let _made = own.band_made(request, false);
        let (_, wait) = Self::asked_holding(&document, request)?;
        Some(wait)
    }

    /// The ticket of number `id` ended at this host, where the number is this
    /// file's: it leaves the file, and the link notifies no turn of it from here.
    /// Under `said` it is given up by name too, by that reason, since its
    /// controller may still hold it. With none no word is owed of it: the close
    /// gave it up, or it ends with a queue the host declines, whose own word is
    /// said ([`Self::asked_declined`]). Neither a ticket the close ended nor one the
    /// file minted is given up by name here. Answers whether the number is this file's.
    ///
    /// One the file minted itself is counted here, once: `client` under `said`,
    /// `turn` with none (its controller's queue took its place). One the close ended
    /// was counted there; one that ends with its request's decision, as `turn` by
    /// [`Self::asked_decided`].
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
    /// the host waits on the queue's ticket, so it is given up by name. The
    /// ticket `stated` in the ask leaves the file with it: that word names
    /// it, or the queue took its place at the controller. A number no
    /// controller mints names no ticket, and nothing is said of it.
    ///
    /// The request states that ticket to the host's engine as it is, whatever
    /// it followed. An encode request with items takes no step of an admission
    /// under `enforce` there ([`unleased`](crate::engine::in_process::admitted::unleased)),
    /// so that engine counts no answer of it. One with no item is not declined so.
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

    /// The block size that the frame which took the controller's ticket of
    /// number `id` stated. Its controller counted the ticket's held blocks
    /// by it, so the frame that hands the ticket back states it again.
    pub(in crate::engine::in_process) fn asked_hashed(&self, id: u64) -> Option<u32> {
        let hashed = self.tickets.asked.file.lock().held.get(&id)?.hashed;
        (wired(id) && hashed != 0).then_some(hashed)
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

    /// [`InProcess::close_admission`] for this file's tickets. Each that waits
    /// ends with its retry hint, and one a controller issued is given up by name.
    /// It stays on file until its host reads that end ([`Self::asked_turned`]),
    /// or until the upkeep drops it. One whose turn came stands, as in the
    /// engine's own file: its host asks again, or gives it up. A queue a
    /// controller answers from here on is given up at once ([`Self::asked_held`]).
    /// Answers how many tickets this call ended.
    ///
    /// The close is the one end of every ticket the file minted itself, one that
    /// waits and one between two waits: each is counted as `closed` here, once,
    /// and leaves the gauge. What ends it on the file later counts nothing more.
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
