//! The tickets a controller issued this host's requests, and the host's own for a request its
//! controller gave no answer; own tickets bear [`LeaseId::OWN`] and [`UNANSWERED`].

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

use super::{unanswered, Terms, Wait, Waiter, Wakes, UNANSWERED};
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

const HINT: (u16, u16) = (1, 1);

#[derive(Debug)]
struct Held {
    waiter: Arc<Waiter>,
    link: Link,
    until: Instant,
    own: Option<Own>,
    /// Whether this controller's ticket replaced one the file minted, or one that
    /// followed it; that mint counted its request `held` ([`InProcess::asked_decided`]).
    follows_own: bool,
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

fn ended(engine: &Engine, own: &Own, end: TicketEnd, now: Instant) {
    if let Some(admitted) = engine.admitted() {
        let waited = now.saturating_duration_since(own.since);
        admitted.ticket_ended(&own.admission, own.band, end, waited);
    }
}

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

#[derive(Clone, Copy, Debug)]
pub(in crate::engine::in_process) enum Again {
    Session,
    Pause(Duration),
    Room(Duration),
}

#[derive(Debug, Default)]
pub(super) struct AskedTickets {
    file: Mutex<File>,
}

#[derive(Debug, Default)]
struct File {
    held: FxHashMap<u64, Held>,
    closed: bool,
    minted: u64,
    own: FxHashMap<Arc<str>, u32>,
}

impl File {
    fn leave(&mut self, id: u64) -> Option<Held> {
        let held = self.held.remove(&id)?;
        uncount(&mut self.own, &held);
        Some(held)
    }
}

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

const fn asked(id: u64) -> bool {
    wired(id) || id & UNANSWERED != 0
}

/// Never 0 and never under the bit of a host's own ids; a word of such a ticket crosses the wire,
/// and a word of the host's own does not.
const fn wired(id: u64) -> bool {
    id != 0 && id & LeaseId::OWN == 0
}

fn gone(link: &Link, id: u64) {
    link.lets_go(id);
    link.queue_frame(wire::ticket_released(id, ReleaseReason::Abandoned));
}

/// A turn can cross the word that ends a controller's ticket, so it is remembered as let go; no
/// controller notifies the turn of one the file minted.
fn let_go(link: &Link, id: u64) {
    if wired(id) {
        link.lets_go(id);
    } else {
        link.forgets(id);
    }
}

/// The mint counted the request `held`, so by this number the host's engine counts no second answer
/// of it under `enforce`.
const fn counted_at_mint(stated: Ticket) -> Ticket {
    Ticket {
        id: LeaseId::OWN | UNANSWERED,
        max_wait_micros: stated.max_wait_micros,
    }
}

impl InProcess {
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
            self.count_shed(ShedReason::PolicyDeclined, ADMISSION_CLOSED);
            return Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: ADMISSION_CLOSED,
                retry_after_secs: terms.hint(seed),
                side: None,
            };
        }
        let stated = request.ticket.filter(|stated| stated.id != id);
        let mut follows_own = stated.is_some_and(|stated| unanswered(stated.id));
        let first = stated.and_then(|stated| {
            let held = file.leave(stated.id)?;
            let_go(&held.link, stated.id);
            if let Some(own) = &held.own {
                ended(engine, own, TicketEnd::Turn, Instant::now());
            }
            follows_own |= held.follows_own;
            Some(held.until)
        });
        match file.held.entry(id) {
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
                });
            }
        }
        Unplaced::Held(Ticket {
            id,
            max_wait_micros: queue.max_wait_micros,
        })
    }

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
        // The ask found no session; one that stood since told the waiters it found, not this one.
        if pause.is_none() && link.stands() {
            waiter.turned();
        }
        Some(Ticket {
            id,
            max_wait_micros: u32::try_from(left.as_micros()).unwrap_or(u32::MAX),
        })
    }

    #[cold]
    pub(in crate::engine::in_process) fn asked_own(
        &self,
        link: &Link,
        request: &PlaceRequest<'_>,
        again: Again,
        first: Option<Box<KeptAsk>>,
    ) -> Option<Unplaced> {
        let document = self.in_force();
        // The request's band as the document makes it: the ticket is
        // held, counted and kept in that band.
        let own = self.under(&document);
        let made = own.band_made(request, false);
        let (admission, longest) = Self::asked_holding(&document, request)?;
        let admitted = document.spec.engine().admitted()?;
        // Load limits made here would count no worker, since no list is asked for them, and nothing
        // would read them.
        let (name, hold) = admitted.hold_of(admission)?;
        let terms = Terms {
            queue_timeout: longest,
            queue_size: hold.queue_size,
            retry_after: hold.retry_after_s,
        };
        let told = move || super::super::refusal::told_scheduler(own, request, name);
        own.count_cut(made.as_ref());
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
        // An entry's minted tickets are counted only once the admission's whole count reaches the
        // entry's cap; a band no entry names has no cap of its own. The admission's cap bounds
        // every band.
        let own = hold.entries.of_band(request.band());
        let full_entry = own.is_some_and(|entry| {
            let cap = usize::from(entry.queue_size);
            let theirs = |mine: &&Own| entry.names(mine.band) && *mine.admission == *name;
            let minted = file.held.values().filter_map(|held| held.own.as_ref());
            waiting >= u32::from(entry.queue_size) && minted.filter(theirs).take(cap).count() >= cap
        });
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
        };
        file.held.insert(id, held);
        drop(file);
        admitted.judged(admission, request.band(), Judged::Held);
        told();
        let wait = longest.as_micros();
        let ticket = Ticket {
            id,
            max_wait_micros: u32::try_from(wait).unwrap_or(u32::MAX),
        };
        Some(Unplaced::Held(self.asked_kept(id, again).unwrap_or(ticket)))
    }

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
        let (admission, every, ..) = engine.admission_for(request.model, phase)?;
        let wait = engine.admitted()?.held_wait(admission, request.band())?;
        every.then_some((admission, wait))
    }

    #[inline(never)]
    pub(in crate::engine::in_process) fn asked_first_wait(
        &self,
        request: &PlaceRequest<'_>,
    ) -> Option<Duration> {
        let document = self.in_force();
        let own = self.under(&document);
        let _made = own.band_made(request, false);
        let (_, wait) = Self::asked_holding(&document, request)?;
        Some(wait)
    }

    /// Answers whether the number is this file's.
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

    pub(in crate::engine::in_process) fn asked_decided(&self, stated: Ticket) -> Option<Ticket> {
        let said = Some(ReleaseReason::Abandoned);
        let follows_own = self.asked_ended_as(stated.id, said, TicketEnd::Turn)?;
        follows_own.then(|| counted_at_mint(stated))
    }

    pub(in crate::engine::in_process) fn end_no_fallback_ticket(&self, stated: Ticket) {
        if self
            .asked_ended_as(stated.id, Some(ReleaseReason::Abandoned), TicketEnd::Turn)
            .is_none()
        {
            self.given_up(stated.id);
        }
    }

    /// `None` for a number that is not this file's; else whether the ticket left the file here as
    /// one that followed a ticket the file minted itself.
    fn asked_ended_as(&self, id: u64, said: Option<ReleaseReason>, end: TicketEnd) -> Option<bool> {
        if !asked(id) {
            return None;
        }
        let held = self.tickets.asked.file.lock().leave(id);
        let follows_own = held.as_ref().is_some_and(|held| held.follows_own);
        if let Some(held) = held {
            let closed = matches!(held.waiter.read(), Some(Wait::Closed { .. }));
            if let Some(reason) = said.filter(|_| !closed && wired(id)) {
                held.link
                    .lets_go_with(id, wire::ticket_released(id, reason));
            } else {
                let_go(&held.link, id);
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

    pub(in crate::engine::in_process) fn asked_waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        if !asked(id) {
            return None;
        }
        let file = self.tickets.asked.file.lock();
        file.held.get(&id).map(|held| Arc::clone(&held.waiter))
    }

    /// The end of [`InProcess::turn`] for a ticket of this file, whose host's wait on `waiter`
    /// ended as `ended`. `None` for a ticket of the engine's own file. At its turn the ticket stays
    /// on file: the ask that follows states it, and that ask's answer ends it. A wait that ended by
    /// the clock ahead of the ticket's longest one ended for an ask ([`Self::asked_kept`]): it
    /// reads as a turn, and its waiter is told so. Where its longest wait passes it is given up as
    /// expired (counted `waited`); where dropped, as abandoned. The close gave it up already: it
    /// leaves the file where its host reads that end. A ticket the file minted itself waits by the
    /// same rule, and no word of it is said to a controller.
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
            Wait::Expired { retry_after_secs } => {
                self.asked_ended(id, None);
                Turn::Waited { retry_after_secs }
            }
            Wait::Late => {
                // A wait that ended ahead of the ticket's longest one ended for an ask.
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
                self.asked_ended_as(id, Some(ReleaseReason::Expired), TicketEnd::Waited);
                Turn::Waited {
                    retry_after_secs: waiter.hint(),
                }
            }
        })
    }

    /// The close is the one end of every ticket the file minted itself: each is counted as `closed`
    /// here, once, and what ends it later counts nothing more.
    pub(super) fn asked_closed(&self) -> usize {
        let now = Instant::now();
        let mut minted = Vec::new();
        let closed: Vec<(u64, Link, Arc<Waiter>)> = {
            let mut file = self.tickets.asked.file.lock();
            file.closed = true;
            let File { held, own, .. } = &mut *file;
            for ticket in held.values_mut() {
                uncount(own, ticket);
                minted.extend(ticket.own.take());
            }
            let waits = |(id, held): (&u64, &Held)| {
                held.waiter
                    .mark_closed()
                    .then(|| (*id, held.link.clone(), Arc::clone(&held.waiter)))
            };
            held.iter().filter_map(waits).collect()
        };
        let count = closed.len();
        let mut wakes = Wakes::default();
        for (id, link, waiter) in closed {
            if wired(id) {
                link.lets_go_with(id, wire::ticket_released(id, ReleaseReason::Abandoned));
            } else {
                let_go(&link, id);
            }
            wakes.push_waiter(waiter);
        }
        if !minted.is_empty() {
            let document = self.in_force();
            for mine in &minted {
                ended(document.spec.engine(), mine, TicketEnd::Closed, now);
            }
        }
        drop(wakes);
        count
    }

    /// A controller's own pass ends a stale ticket by [`DISPATCH_TTL`] too, so no word is said.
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
