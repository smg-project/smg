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
//! time was named. An ask that states a ticket waits for its answer as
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
//! such a request. It waits on a ticket of the host's own
//! ([`InProcess::asked_own`]), filed here. No controller tells its
//! turn: the request asks again as one that kept its ticket.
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

use super::{Room, Terms, Wait, Waiter, CLOSED};
use crate::{
    engine::{
        decision::{Queue, ShedReason, ADMISSION, ADMISSION_CLOSED},
        in_process::{
            place::{PlaceRequest, Ticket, Turn, Unplaced},
            InProcess, WorkerLists,
        },
        view::Phase,
    },
    service::client::{wire, Link},
    tracking::lease::{LeaseId, ReleaseReason, DISPATCH_TTL},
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
    /// The admission whose cap bounds the ticket, where the file minted
    /// it itself.
    own: Option<Arc<str>>,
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
    /// How many of them it holds, by the admission whose cap bounds
    /// them.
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
/// minted itself, where it is one of them.
fn uncount(own: &mut FxHashMap<Arc<str>, u32>, ticket: &Held) {
    let Some(name) = &ticket.own else {
        return;
    };
    if let Some(count) = own.get_mut(name) {
        *count -= 1;
        if *count == 0 {
            own.remove(name);
        }
    }
}

/// The bit, under the bit of a host's own ids, of a number this file mints
/// itself. The engine's own file counts its numbers below it.
const UNANSWERED: u64 = 1 << 62;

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

impl InProcess {
    /// What the host reads of `queue`, the ticket its controller answered
    /// `request` over `link`.
    ///
    /// A host that holds requests is answered the ticket
    /// ([`Unplaced::Held`]), filed here with the link's reader told of it.
    /// The ticket waits what the queue states is left, from this call. A
    /// number that takes the place of the ticket the request stated waits
    /// no longer than that one had left: a request's wait runs from its
    /// first answer.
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
        let range = named.and_then(|(admission, ..)| engine.admitted()?.retry_range(admission));
        let terms = Terms {
            retry_after: range.unwrap_or(HINT),
            ..Terms::default()
        };
        let mut file = self.tickets.asked.file.lock();
        if file.closed {
            drop(file);
            gone(link, id);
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
        let first = stated.and_then(|stated| {
            let held = file.leave(stated.id)?;
            held.link.lets_go(stated.id);
            Some(held.until)
        });
        match file.held.entry(id) {
            // Answered again: a waiter that ended, or that was to end by
            // the clock, gives way to a new one, to the same deadline.
            Entry::Occupied(mut on_file) => {
                let held = on_file.get_mut();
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
    /// ticket's link, and `pause` behind this call: the refusal's retry
    /// time, or the pause of an ask that named none. With no `pause` the
    /// ask found no session, and the wait ends at the next one: at once
    /// where one stands by now, which told the waiters it found. A turn
    /// that the link kept for the ticket ends it at once too
    /// ([`Link::holds`]): one told since the wait before this one ended.
    ///
    /// `None` for a ticket that is on file no more, for one of the
    /// engine's own file, and behind the close: the host's engine decides
    /// such a request.
    pub(in crate::engine::in_process) fn asked_kept(
        &self,
        id: u64,
        pause: Option<Duration>,
    ) -> Option<Ticket> {
        if !asked(id) {
            return None;
        }
        let now = Instant::now();
        let (waiter, link, left) = {
            let mut file = self.tickets.asked.file.lock();
            if file.closed {
                return None;
            }
            let held = file.held.get_mut(&id)?;
            let again = pause.and_then(|pause| now.checked_add(pause));
            let ends = again.map_or(held.until, |again| again.min(held.until));
            held.waiter = waiter_until(ends, held.waiter.seed, held.waiter.terms);
            held.link.holds(id, &held.waiter);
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

    /// The host's own ticket for `request`, whose first ask got no answer
    /// over `link`: `None` where this host places the request itself.
    ///
    /// Only a controller places a request of a band its admission holds.
    /// A host that holds requests knows such a band by its own document:
    /// the admission that every binding of the request's model names, in
    /// `enforce`, for the request's band. No line is read. Under a
    /// controller the host hears no load report, and its counts are one
    /// gateway's.
    ///
    /// The request waits on a ticket this file mints ([`UNANSWERED`]), the
    /// admission's longest wait at most. No controller tells its turn: it
    /// asks again as a request that kept its ticket does, behind `pause`
    /// ([`Self::asked_kept`]), and its frame states no ticket. The
    /// admission's cap bounds how many of the admission's requests wait
    /// so, and no series of the admission counts them. Behind the host's
    /// close the request reads the close's shed.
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
        pause: Option<Duration>,
    ) -> Option<Unplaced> {
        let document = self.in_force();
        let engine = document.spec.engine();
        if request.attempt != 0 || request.asked_again || !engine.host_holds() {
            return None;
        }
        let phase = match request.lists {
            WorkerLists::Single(_) => Phase::Single,
            _ => Phase::Prefill,
        };
        let (admission, every, _) = engine.admission_for(request.model, phase)?;
        let lines = engine.admitted()?.lines(admission, request.model)?;
        if !every || !lines.hold().enforce || !lines.holds(request.priority) {
            return None;
        }
        let terms = Room::terms(&*lines);
        let mut file = self.tickets.asked.file.lock();
        file.minted += 1;
        let seed = file.minted;
        let waiting = file.own.get(lines.name()).copied().unwrap_or(0);
        let refused = if file.closed {
            Some((ShedReason::PolicyDeclined, ADMISSION_CLOSED))
        } else if waiting >= u32::from(terms.queue_size) {
            Some((ShedReason::FlowLimit, ADMISSION))
        } else {
            None
        };
        if let Some((reason, emptied_by)) = refused {
            return Some(Unplaced::Shed {
                reason,
                emptied_by,
                retry_after_secs: terms.hint(seed),
                side: None,
            });
        }
        let id = LeaseId::OWN | UNANSWERED | seed;
        let until = Instant::now() + terms.queue_timeout;
        let name: Arc<str> = Arc::from(lines.name());
        *file.own.entry(Arc::clone(&name)).or_default() += 1;
        let held = Held {
            waiter: waiter_until(until, seed, terms),
            link: link.clone(),
            until,
            own: Some(name),
        };
        file.held.insert(id, held);
        drop(file);
        let wait = terms.queue_timeout.as_micros();
        let ticket = Ticket {
            id,
            max_wait_micros: u32::try_from(wait).unwrap_or(u32::MAX),
        };
        // The request asks again as one that kept its ticket. Behind a
        // close that came since, its wait reads the close.
        Some(Unplaced::Held(self.asked_kept(id, pause).unwrap_or(ticket)))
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
    pub(in crate::engine::in_process) fn asked_ended(
        &self,
        id: u64,
        said: Option<ReleaseReason>,
    ) -> bool {
        if !asked(id) {
            return false;
        }
        let held = self.tickets.asked.file.lock().leave(id);
        if let Some(held) = held {
            held.link.lets_go(id);
            let closed = matches!(held.waiter.read(), Some(Wait::Closed { .. }));
            if let Some(reason) = said.filter(|_| !closed && wired(id)) {
                held.link.queue_frame(wire::ticket_released(id, reason));
            }
        }
        true
    }

    /// The host's own engine declines the request that its controller
    /// queued under `queue` over `link`: an encode request whose columns
    /// turned across the wait ([`InProcess::place_asked`]). No request of
    /// the host waits on the queue's ticket, so it is given up by name.
    /// The ticket `stated` in the ask leaves the file with it: that word
    /// names it, or the queue took its place at the controller. A number
    /// no controller mints names no ticket, and nothing is said of it.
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

    /// The wait the ticket of number `id` has left on this host's clock,
    /// where it is on file here: the ask that states it waits no shorter
    /// ([`InProcess::place_asked`]). The file is read by the number alone,
    /// whatever bit it bears.
    pub(in crate::engine::in_process) fn asked_left(&self, id: u64) -> Option<Duration> {
        let until = self.tickets.asked.file.lock().held.get(&id)?.until;
        Some(until.saturating_duration_since(Instant::now()))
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
                self.asked_ended(id, Some(ReleaseReason::Abandoned));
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
    pub(super) fn asked_closed(&self) -> usize {
        let ended: Vec<(u64, Arc<Waiter>, Link)> = {
            let mut file = self.tickets.asked.file.lock();
            file.closed = true;
            let waits = |(id, held): (&u64, &Held)| {
                let waiting = held.waiter.read().is_none();
                waiting.then(|| (*id, Arc::clone(&held.waiter), held.link.clone()))
            };
            file.held.iter().filter_map(waits).collect()
        };
        let count = ended.len();
        for (id, waiter, link) in ended {
            link.lets_go(id);
            waiter.end(CLOSED | u32::from(waiter.hint()) << 8);
            if wired(id) {
                link.queue_frame(wire::ticket_released(id, ReleaseReason::Abandoned));
            }
        }
        count
    }

    /// The upkeep's pass over this file's tickets. One that nobody waited
    /// on leaves the file a lease's dispatch deadline behind its longest
    /// wait, whatever its waiter's own deadline. Its controller's own
    /// pass ends it by the same bound, so no word is said of it. One the
    /// file minted itself leaves by the same bound.
    pub(in crate::engine::in_process) fn asked_swept(&self, now: Instant) {
        let mut file = self.tickets.asked.file.lock();
        let File { held, own, .. } = &mut *file;
        held.retain(|&id, ticket| {
            let stale = now.saturating_duration_since(ticket.until) >= DISPATCH_TTL;
            if stale {
                ticket.link.lets_go(id);
                uncount(own, ticket);
            }
            !stale
        });
    }
}
