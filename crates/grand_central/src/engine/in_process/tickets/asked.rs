//! The tickets a controller issued this host's requests.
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
//! A ticket that ends here is given up by name (`Released.ticket`), so its
//! controller's order moves up at once. So is one that an answer ended. A
//! controller reads a stated ticket at its hold alone: an answer made
//! ahead of that step left the ticket on its file. A queue under another
//! number is the hold's own answer, and the ticket it takes the place of
//! leaves this file with no word.
//!
//! No number of a controller bears the bit of a host's own ids
//! ([`LeaseId::OWN`]), so the two files share no ticket. This one stands
//! under a lock of its own, which a request takes only where it is queued
//! or states a ticket.

use std::{
    sync::{atomic::AtomicU32, Arc},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::sync::Notify;

use super::{Terms, Wait, Waiter, CLOSED};
use crate::{
    engine::{
        decision::{Queue, ShedReason, ADMISSION_CLOSED},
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

/// A ticket on file: what its host waits on, and the link of the
/// controller that issued it.
#[derive(Debug)]
struct Held {
    waiter: Arc<Waiter>,
    link: Link,
}

/// The tickets a controller issued this host's requests, by number, and
/// whether the host closed the step ([`InProcess::close_admission`]).
#[derive(Debug, Default)]
pub(super) struct AskedTickets {
    file: Mutex<File>,
}

#[derive(Debug, Default)]
struct File {
    held: FxHashMap<u64, Held>,
    closed: bool,
}

/// Whether `id` is a number a controller mints: never 0, and never under
/// the bit of a host's own ids.
const fn asked(id: u64) -> bool {
    id != 0 && id & LeaseId::OWN == 0
}

/// Gives up the ticket of number `id` over `link`, which this host never
/// filed: by name, as abandoned. The link remembers the ticket as let go,
/// so a turn that crosses the word takes no place among the turns it
/// keeps ([`Link::lets_go`]).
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
    /// The ticket waits what the queue states is left, from this call. One
    /// answered again keeps its file and its wait. A number that takes the
    /// place of the ticket the request stated waits no longer than that
    /// one had left: a request's wait runs from its first answer.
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
        if !asked(id) {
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
            let held = file.held.remove(&stated.id)?;
            held.link.lets_go(stated.id);
            Some(held.waiter.deadline)
        });
        file.held.entry(id).or_insert_with(|| {
            let left = Instant::now() + Duration::from_micros(queue.max_wait_micros.into());
            let waiter = Arc::new(Waiter {
                end: AtomicU32::new(0),
                wake: Notify::new(),
                deadline: first.map_or(left, |first| first.min(left)),
                seed,
                terms,
            });
            link.holds(id, &waiter);
            let link = link.clone();
            Held { waiter, link }
        });
        Unplaced::Held(Ticket {
            id,
            max_wait_micros: queue.max_wait_micros,
        })
    }

    /// The ticket of number `id` ended at this host, where a controller
    /// issued it: it leaves the file, and the link tells no turn of it
    /// from here. Under `said` it is given up by name too, by that reason:
    /// its controller may still hold it. With none no word is owed of it:
    /// the close gave it up, or it ends with a queue the host declines,
    /// whose own word is said ([`Self::asked_declined`]). A ticket the
    /// close ended was given up there, and is said no second time. The
    /// answer is whether a controller mints such a number: a ticket of
    /// the engine's own file is none of this file's.
    pub(in crate::engine::in_process) fn asked_ended(
        &self,
        id: u64,
        said: Option<ReleaseReason>,
    ) -> bool {
        if !asked(id) {
            return false;
        }
        let held = self.tickets.asked.file.lock().held.remove(&id);
        if let Some(held) = held {
            held.link.lets_go(id);
            let closed = matches!(held.waiter.read(), Some(Wait::Closed { .. }));
            if let Some(reason) = said.filter(|_| !closed) {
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
        if asked(queue.ticket) {
            gone(link, queue.ticket);
        }
    }

    /// What the host of the ticket of number `id` waits on, where a
    /// controller issued it and it is on file.
    pub(in crate::engine::in_process) fn asked_waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        if !asked(id) {
            return None;
        }
        let file = self.tickets.asked.file.lock();
        file.held.get(&id).map(|held| Arc::clone(&held.waiter))
    }

    /// The end of [`InProcess::turn`] for a ticket a controller issued,
    /// whose host's wait on `waiter` ended as `ended`. `None` for a ticket
    /// of the engine's own file. At its turn the ticket stays on file: the
    /// ask that follows states it, and that ask's answer ends it. Where
    /// its longest wait passes it is given up by name, and so it is where
    /// the wait is dropped: the guard of that wait gives it up. The close
    /// gave it up already: it leaves the file where its host reads that
    /// end.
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
                self.asked_ended(id, Some(ReleaseReason::Abandoned));
                Turn::Waited {
                    retry_after_secs: waiter.hint(),
                }
            }
        })
    }

    /// [`InProcess::close_admission`] for the tickets a controller issued.
    /// Each that waits ends with its retry hint and is given up by name.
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
            link.queue_frame(wire::ticket_released(id, ReleaseReason::Abandoned));
        }
        count
    }

    /// The upkeep's pass over the tickets a controller issued. One that
    /// nobody waited on leaves the file a lease's dispatch deadline behind
    /// its longest wait. Its controller's own pass ends it by the same
    /// bound, so no word is said of it.
    pub(in crate::engine::in_process) fn asked_swept(&self, now: Instant) {
        let mut file = self.tickets.asked.file.lock();
        file.held.retain(|&id, held| {
            let stale = now.saturating_duration_since(held.waiter.deadline) >= DISPATCH_TTL;
            if stale {
                held.link.lets_go(id);
            }
            !stale
        });
    }
}
