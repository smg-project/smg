//! The tickets an admission holds in a host's own process.
//!
//! A request of a held band that finds no room takes a ticket
//! ([`Tickets::admit`]), and its host waits for the ticket's turn
//! ([`Waiter::ended`]). The tickets of one admission and one model stand in
//! one order: the higher band first, then the earlier arrival. Only the
//! first takes a turn, where its part fits every line. The turn books that
//! part in the same step ([`Room::book`]), so the room a load report opens
//! is handed out once.
//!
//! The file is the engine's, for its life: a ticket stays with the
//! admission of its name where a later document is put in force
//! ([`Tickets::applied`]). It stands under one lock. A request outside
//! the held bands never takes it, and a request of a held band takes it
//! only where a line is crossed or a ticket waits ([`Lines::open`]).
//!
//! **A turn's booking and its document.** The file outlives each
//! document, and a turn books on the room of one. So a turn names the
//! room it booked on ([`Room::number`]): its booking is handed to its
//! request, or ended, on that room alone. The orders are woken on the
//! rooms of the document the file last heard put in force
//! ([`Tickets::applied`]). A call that is lent an earlier document
//! takes no ticket whose turn came off the file, since it could not end
//! that turn's booking on the lines in force: a request decided under
//! one passes with nothing booked, and a ticket given up under one ends
//! at the upkeep.
//!
//! **One end a ticket.** A ticket is counted once ([`Room::ended`]): at
//! the ask that takes its turn up, at its longest wait, at the close,
//! where its host gives it up, or where no ask took its turn up. The
//! close counts every ticket on file, a turn that stands among them. A
//! ticket that a later document holds no more is counted where that
//! document is applied, as a turn: an ask that hands the ticket back
//! behind it counts none. Its wait runs from its issue to the instant
//! its waiting ended: its turn, its longest wait, the close or the
//! give-up.
//! The count goes to the room in force, and for a ticket the document
//! holds no more to its admission's name, where that stands in the
//! document ([`Rooms::unheld`]): a name keeps its counts through a push
//! to `log-only`. A ticket whose admission left the document has no row
//! to be counted in.
//! A ticket that a call lent an earlier document leaves on file is
//! counted where the upkeep ends it: as abandoned where its turn came,
//! and as waited out otherwise.

use std::{
    cmp::Reverse,
    collections::BTreeSet,
    future::Future,
    ops::Deref,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::sync::Notify;
use tracing::info;

use super::{document::InForce, place::Turn, InProcess};
use crate::{
    engine::{
        framework::admission::{Lines, Part, TicketEnd, DECODES},
        view::Phase,
    },
    tracking::lease::DISPATCH_TTL,
};

/// One admission's lines over one model's pools, as the document in force
/// keeps them, and what that document says of the admission's tickets.
pub(crate) trait Room {
    /// Whether the admission holds `band`.
    fn holds(&self, band: i32) -> bool;
    /// Books `part` on the lines of `pools` where it fits every line,
    /// none of them crossed: whether it stands booked.
    fn book(&self, part: Part, pools: u8) -> bool;
    /// Ends such a booking.
    fn unbook(&self, part: Part, pools: u8);
    /// Whether a pool of the lines holds no worker at all.
    fn unstaffed(&self) -> bool;
    /// Whether no list of a pool of the lines stands, said once a pass
    /// of the lines: its host holds a list that no request asked yet.
    fn unlisted(&self) -> bool;
    /// The room's number, which no other room of the process has: a
    /// turn names the room it booked on by it.
    fn number(&self) -> u64;
    /// Says whether a ticket waits: the word a held band reads first.
    fn waits(&self, any: bool);
    /// The admission's longest wait, its cap and its retry range.
    fn terms(&self) -> Terms;
    /// Counts one ticket of `band` that ended so, behind a wait of
    /// `waited`.
    fn ended(&self, band: i32, end: TicketEnd, waited: Duration);
}

/// A room read through what lends it.
impl<P: Deref<Target: Room>> Room for P {
    fn holds(&self, band: i32) -> bool {
        (**self).holds(band)
    }

    fn book(&self, part: Part, pools: u8) -> bool {
        (**self).book(part, pools)
    }

    fn unbook(&self, part: Part, pools: u8) {
        (**self).unbook(part, pools);
    }

    fn unstaffed(&self) -> bool {
        (**self).unstaffed()
    }

    fn unlisted(&self) -> bool {
        (**self).unlisted()
    }

    fn number(&self) -> u64 {
        (**self).number()
    }

    fn waits(&self, any: bool) {
        (**self).waits(any);
    }

    fn terms(&self) -> Terms {
        (**self).terms()
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        (**self).ended(band, end, waited);
    }
}

/// A model's lines, as the file's room.
impl Room for Lines {
    fn holds(&self, band: i32) -> bool {
        Self::holds(self, band)
    }

    fn book(&self, part: Part, pools: u8) -> bool {
        Self::book(self, part, pools)
    }

    fn unbook(&self, part: Part, pools: u8) {
        Self::unbook(self, part, pools);
    }

    fn unstaffed(&self) -> bool {
        Self::unstaffed(self)
    }

    fn unlisted(&self) -> bool {
        Self::unlisted(self)
    }

    fn number(&self) -> u64 {
        Self::number(self)
    }

    fn waits(&self, any: bool) {
        Self::waits(self, any);
    }

    fn terms(&self) -> Terms {
        let hold = self.hold();
        Terms {
            queue_timeout: Duration::from_millis(hold.queue_timeout_ms.into()),
            queue_size: hold.queue_size,
            retry_after: hold.retry_after_s,
        }
    }

    fn ended(&self, band: i32, end: TicketEnd, waited: Duration) {
        Self::ended(self, band, end, waited);
    }
}

/// The document in force, as the file asks it for an order's room.
pub(crate) trait Rooms {
    /// The room as the document lends it.
    type Room<'a>: Room
    where
        Self: 'a;

    /// The room of `admission` for `model`, whose requests book the pools
    /// `pools`: `None` where the document holds no request of the two,
    /// since the name left it, no binding of the model names it, or it is
    /// on under `enforce` no more.
    fn room<'a>(&'a self, admission: &str, model: &str, pools: u8) -> Option<Self::Room<'a>>;

    /// The number of the document put in force: a later one's is the
    /// higher. A document held for a profile a request names says the
    /// number of the one it is held beside.
    fn number(&self) -> u64;

    /// Counts one ticket of `admission`'s band `band` that the document
    /// holds no more: it ended so, behind a wait of `waited`. The count
    /// is the name's, where an admission of that name is on in the
    /// document, in either mode: a push that ends a hold keeps the name's
    /// counts. A name that left the document counts nothing.
    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration);
}

/// What an admission says of its tickets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Terms {
    /// The longest a ticket waits (`queue_timeout_ms`).
    pub queue_timeout: Duration,
    /// The most tickets the admission holds in one host (`queue_size`).
    pub queue_size: u16,
    /// The range a refusal's retry hint is drawn from (`retry_after_s`).
    pub retry_after: (u16, u16),
}

impl Terms {
    /// A refusal's retry hint: a second of the range, drawn by its
    /// request's seed, so the requests refused together come back apart.
    pub(crate) fn hint(&self, seed: u64) -> u16 {
        let (min, max) = self.retry_after;
        let span = u64::from(max.saturating_sub(min)) + 1;
        min.saturating_add(u16::try_from(seed % span).unwrap_or(0))
    }
}

/// A request of a held band, as its decision states it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Asked<'a> {
    /// The admission its binding names.
    pub admission: &'a str,
    /// Its model.
    pub model: &'a str,
    /// Its priority band.
    pub band: i32,
    /// Its part of a line: the request and its prompt's tokens.
    pub part: Part,
    /// The pools it books: a plan's one, or a pair's two.
    pub pools: u8,
    /// Its seed.
    pub seed: u64,
    /// The ticket it carries, at its turn.
    pub ticket: Option<u64>,
    /// The longest wait a request that hands a ticket back was told with
    /// that ticket: a ticket it takes again waits that long at most, from
    /// its own issue. What the request waited already is not taken off.
    /// `None` for a request that carries no ticket.
    pub wait_left: Option<Duration>,
    /// The word a ticket's number is minted under: the bit of a host's
    /// own ids in a host's own process, as a lease's id bears it
    /// ([`LeaseId::OWN`](crate::tracking::lease::LeaseId::OWN)).
    pub minted_under: u64,
}

/// What the file answers a request of a held band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admitted {
    /// The profile decides the request. `booked` is the part that stands
    /// booked for it and the pools it stands on, and its caller ends that
    /// booking: the request's own part, or at its ticket's turn the part
    /// the turn booked, whatever size the request states then.
    Passed {
        /// The part booked and its pools: `None` where nothing is booked.
        booked: Option<(Part, u8)>,
    },
    /// The request takes a ticket.
    Held {
        /// The ticket's number.
        id: u64,
        /// The longest wait left to it, in microseconds.
        max_wait_micros: u32,
    },
    /// The admission holds its `queue_size` tickets.
    Full {
        /// The refusal's retry hint.
        retry_after_secs: u16,
    },
    /// The step is closed.
    Closed {
        /// The refusal's retry hint.
        retry_after_secs: u16,
    },
}

/// How a ticket's wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Its turn came.
    Now,
    /// The step was closed.
    Closed {
        /// The refusal's retry hint.
        retry_after_secs: u16,
    },
    /// Its longest wait passed.
    Late,
}

/// The word of a waiter whose ticket's turn came.
const NOW: u32 = 1;
/// The word of a waiter the close ended, under its retry hint.
const CLOSED: u32 = 2;

/// What a ticket's host waits on.
#[derive(Debug)]
pub(crate) struct Waiter {
    /// 0 while the ticket waits, then how its wait ended: [`NOW`], or
    /// [`CLOSED`] with the retry hint above its low byte.
    end: AtomicU32,
    wake: Notify,
    /// The instant the ticket's longest wait passes.
    deadline: Instant,
    /// The request's seed and the terms its ticket was issued under: a
    /// refusal of a ticket that left the file draws its hint from them.
    seed: u64,
    terms: Terms,
}

impl Waiter {
    fn end(&self, word: u32) {
        self.end.store(word, Ordering::Release);
        // A word said ahead of the host's first poll keeps its permit.
        self.wake.notify_one();
    }

    fn read(&self) -> Option<Wait> {
        match self.end.load(Ordering::Acquire) {
            0 => None,
            NOW => Some(Wait::Now),
            closed => Some(Wait::Closed {
                retry_after_secs: u16::try_from(closed >> 8).unwrap_or(u16::MAX),
            }),
        }
    }

    /// The hint of a refusal the file no longer draws: by the terms the
    /// ticket was issued under.
    pub(crate) fn hint(&self) -> u16 {
        self.terms.hint(self.seed)
    }

    /// Ends at the ticket's turn, at the close, or where its longest wait
    /// passes: the wait arms the one timer, on the runtime it is polled
    /// in.
    pub(crate) async fn ended(&self) -> Wait {
        let late = tokio::time::sleep_until(tokio::time::Instant::from_std(self.deadline));
        tokio::pin!(late);
        loop {
            let woken = self.wake.notified();
            if let Some(end) = self.read() {
                return end;
            }
            tokio::select! {
                () = woken => {}
                () = &mut late => return self.read().unwrap_or(Wait::Late),
            }
        }
    }
}

/// Where a ticket on file stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stands {
    /// In its order.
    Waiting,
    /// Its turn came at the instant. Where the turn booked its part, the
    /// number is the room's it booked on ([`Room::number`]): the booking
    /// stands on that room's lines, and is handed to its request or ended
    /// on that room alone.
    Turned(Instant, Option<u64>),
    /// The close ended it: its host reads so at its wait.
    Closed,
}

#[derive(Debug)]
struct Ticket {
    admission: Arc<str>,
    model: Arc<str>,
    band: i32,
    part: Part,
    pools: u8,
    stands: Stands,
    /// When it was issued: its wait runs from here.
    issued: Instant,
    /// Its end was counted while it stayed on file: at the close, or where
    /// a later document held it no more. No later end of it counts.
    counted: bool,
    waiter: Arc<Waiter>,
}

impl Ticket {
    fn turn(&mut self, now: Instant, booked: Option<u64>) {
        self.stands = Stands::Turned(now, booked);
        self.waiter.end(NOW);
    }

    /// How long the ticket waited, where its waiting ended at `until`: a
    /// ticket whose turn came waited until that turn.
    fn waited(&self, until: Instant) -> Duration {
        let until = match self.stands {
            Stands::Turned(at, _) => at,
            Stands::Waiting | Stands::Closed => until,
        };
        until.saturating_duration_since(self.issued)
    }

    /// Counts the ticket's `end` on `room`, behind the wait that ended at
    /// `until` ([`Self::waited`]). A ticket whose end was counted while it
    /// stayed on file counts none again.
    fn ended(&self, room: &(impl Room + ?Sized), end: TicketEnd, until: Instant) {
        if !self.counted {
            room.ended(self.band, end, self.waited(until));
        }
    }
}

/// One admission's waiting tickets.
#[derive(Debug, Default)]
struct Held {
    /// How many wait, over every model: what the cap bounds.
    waiting: u32,
    /// Each model's order: the higher band first, then the lower number.
    orders: FxHashMap<Arc<str>, BTreeSet<(Reverse<i32>, u64)>>,
}

#[derive(Debug, Default)]
struct File {
    /// Set at the close: no ticket is issued behind it.
    closed: bool,
    /// The number of the document the file last heard put in force
    /// ([`Tickets::applied`]), or of its engine's first
    /// ([`Tickets::under`]). An order is woken on its rooms and on no
    /// other, and a call that is lent an earlier document takes no
    /// ticket whose turn came off the file.
    under: u64,
    /// The tickets issued so far: the next one's number, under the word
    /// its request states ([`Asked::minted_under`]).
    issued: u64,
    /// Every ticket on file, by its number.
    tickets: FxHashMap<u64, Ticket>,
    /// The waiting tickets, by admission.
    held: FxHashMap<Arc<str>, Held>,
}

impl File {
    /// The first tickets of an order take their turns, one after another,
    /// while each fits the room. Over a pool whose lists stand empty every
    /// ticket's turn comes, with nothing booked: its request is shed with
    /// no endpoint. Between two lists of its host a pool's lines count no
    /// worker, and a request alone asks the next list. There one ticket's
    /// turn comes with nothing booked, once a pass of the lines
    /// ([`Room::unlisted`]): its request has the next list asked, and the
    /// others wait. So it is on lines no request asked yet, where a
    /// ticket waits across a pushed document ([`Tickets::applied`]).
    ///
    /// `lent` is the number of the document that lends `room`. An order
    /// is woken on the rooms of the document the file last heard put in
    /// force, and on no other ([`Self::under`]): a turn booked on an
    /// earlier document's room would book lines that went.
    fn wake(&mut self, admission: &str, model: &str, room: &dyn Room, lent: u64, now: Instant) {
        if lent != self.under {
            return;
        }
        let Some(held) = self.held.get_mut(admission) else {
            return;
        };
        let Some(order) = held.orders.get_mut(model) else {
            return;
        };
        let unstaffed = room.unstaffed();
        let unlisted = !unstaffed && !order.is_empty() && room.unlisted();
        while let Some(&(_, id)) = order.first() {
            let mut turned = false;
            if let Some(ticket) = self.tickets.get_mut(&id) {
                let free = unstaffed || unlisted;
                let booked = !free && room.book(ticket.part, ticket.pools);
                if !free && !booked {
                    break;
                }
                ticket.turn(now, booked.then(|| room.number()));
                turned = true;
            }
            order.pop_first();
            held.waiting = held.waiting.saturating_sub(1);
            if unlisted && turned {
                break;
            }
        }
        room.waits(!order.is_empty());
    }

    /// Takes a ticket off the file, and out of its order where it waits.
    fn leave(&mut self, id: u64) -> Option<Ticket> {
        let ticket = self.tickets.remove(&id)?;
        if ticket.stands == Stands::Waiting {
            if let Some(held) = self.held.get_mut(&*ticket.admission) {
                if let Some(order) = held.orders.get_mut(&*ticket.model) {
                    order.remove(&(Reverse(ticket.band), id));
                }
                held.waiting = held.waiting.saturating_sub(1);
            }
        }
        Some(ticket)
    }

    /// Behind a ticket that left: its `end` is counted, with the instant
    /// its waiting ended ([`Ticket::ended`]), its turn's booking ends
    /// where it stands on the room at hand ([`Stands::Turned`]), and the
    /// order it stood in is woken, on the room in force. A turn booked on
    /// the room of an earlier document ends nothing here: those lines
    /// went.
    ///
    /// A call may be lent a later document than the file has heard put
    /// in force ([`Tickets::applied`]). Where that document holds the
    /// ticket no more, no room counts its end: its admission's name
    /// does ([`Rooms::unheld`]), as the end it was. The push's own pass
    /// finds the ticket on file no more.
    fn left(
        &mut self,
        ticket: &Ticket,
        (end, until): (TicketEnd, Instant),
        rooms: &impl Rooms,
        now: Instant,
    ) {
        let Some(room) = rooms.room(&ticket.admission, &ticket.model, ticket.pools) else {
            if !ticket.counted {
                let waited = ticket.waited(until);
                rooms.unheld(&ticket.admission, ticket.band, end, waited);
            }
            return;
        };
        ticket.ended(&room, end, until);
        if matches!(ticket.stands, Stands::Turned(_, Some(on)) if on == room.number()) {
            room.unbook(ticket.part, ticket.pools);
        }
        self.wake(&ticket.admission, &ticket.model, &room, rooms.number(), now);
    }

    /// The orders that hold a ticket, by their two names and the pools
    /// their first ticket books: a model's requests are of one plan.
    fn orders(&self) -> Vec<(Arc<str>, Arc<str>, u8)> {
        let mut named = Vec::new();
        for (admission, held) in &self.held {
            for (model, order) in &held.orders {
                let first = order.first().and_then(|(_, id)| self.tickets.get(id));
                if let Some(first) = first {
                    named.push((Arc::clone(admission), Arc::clone(model), first.pools));
                }
            }
        }
        named
    }

    /// Wakes every order that holds a ticket, on the room in force.
    fn wake_all(&mut self, rooms: &impl Rooms, now: Instant) {
        let lent = rooms.number();
        if lent != self.under {
            return;
        }
        for (admission, model, pools) in self.orders() {
            if let Some(room) = rooms.room(&admission, &model, pools) {
                self.wake(&admission, &model, &room, lent, now);
            }
        }
    }
}

/// The engine's file of tickets.
#[derive(Debug, Default)]
pub(crate) struct Tickets {
    file: Mutex<File>,
}

impl Tickets {
    /// A file that holds no ticket, under the document that lends
    /// `rooms`: its engine's first ([`File::under`]).
    pub(crate) fn under(rooms: &impl Rooms) -> Self {
        let file = File {
            under: rooms.number(),
            ..File::default()
        };
        Self {
            file: Mutex::new(file),
        }
    }

    /// A request of a held band that the open gate did not pass: whether
    /// the profile decides it, it takes a ticket, or it is refused. `room`
    /// is the request's own, and `rooms` lend the room of a ticket that
    /// is another request's.
    ///
    /// A request that carries a ticket whose turn stands is not held
    /// again, where the ticket is its own: of its model and its pools. It
    /// passes on the turn's booking where that stands on the request's
    /// own room, and is handed the part the turn booked, the one its
    /// ticket was issued for. Where a later document names another
    /// admission for the request, or its turn booked lines that went, the
    /// booking ends on its own room and the request passes with nothing
    /// booked. A ticket of another model is no pass: it leaves the file,
    /// its turn's booking ends on its own room, and its request is a new
    /// arrival. So is every other request:
    /// it passes where no ticket of its band or a higher one waits and it
    /// fits, and takes a ticket otherwise, up to the admission's cap and
    /// ahead of the close. Its ticket waits the admission's longest wait,
    /// or the wait its request states is left where that is shorter.
    ///
    /// A request decided under an earlier document than the file last
    /// heard put in force is that document's alone: it passes with
    /// nothing booked, takes no ticket, and no ticket on file is its own.
    ///
    /// Out of line: a request that fits with no lock runs none of it, and
    /// its step holds none of this body.
    #[inline(never)]
    pub(crate) fn admit(
        &self,
        asked: &Asked<'_>,
        room: &dyn Room,
        rooms: &impl Rooms,
        now: Instant,
    ) -> Admitted {
        let mut file = self.file.lock();
        let file = &mut *file;
        if rooms.number() < file.under {
            return Admitted::Passed { booked: None };
        }
        let turned = asked.ticket.filter(|id| {
            let stands = file.tickets.get(id).map(|ticket| ticket.stands);
            matches!(stands, Some(Stands::Turned(..)))
        });
        if let Some(ticket) = turned.and_then(|id| file.tickets.remove(&id)) {
            let own = *ticket.model == *asked.model && ticket.pools == asked.pools;
            // The turn's booking is the request's where it stands on the
            // request's own room. One booked on an earlier document's
            // room stood on lines that went, and one booked on another
            // admission's room ends there.
            let on = room.number();
            let booked = matches!(ticket.stands, Stands::Turned(_, Some(of)) if of == on);
            if own && booked {
                ticket.ended(room, TicketEnd::Turn, now);
                return Admitted::Passed {
                    booked: Some((ticket.part, ticket.pools)),
                };
            }
            // The ask took the turn up where the request is the ticket's
            // own: its end is a turn's, counted on the ticket's own room.
            // A ticket handed back under another model is given up.
            let end = if own {
                TicketEnd::Turn
            } else {
                TicketEnd::Client
            };
            file.left(&ticket, (end, now), rooms, now);
            if own {
                // The request had its turn: no admission holds it again,
                // whichever one the document in force names for it.
                return Admitted::Passed { booked: None };
            }
        }
        if room.unstaffed() {
            return Admitted::Passed { booked: None };
        }
        let terms = room.terms();
        let held = file.held.get(asked.admission);
        let full = held.is_some_and(|held| held.waiting >= u32::from(terms.queue_size));
        let first = held
            .and_then(|held| held.orders.get(asked.model))
            .and_then(BTreeSet::first)
            .copied();
        let ahead = first.is_some_and(|(Reverse(band), _)| band >= asked.band);
        // The word first: a report that opens room behind the test below
        // reads it and wakes the order.
        room.waits(true);
        if !ahead && room.book(asked.part, asked.pools) {
            room.waits(first.is_some());
            return Admitted::Passed {
                booked: Some((asked.part, asked.pools)),
            };
        }
        if file.closed || full {
            room.waits(first.is_some());
            let retry_after_secs = terms.hint(asked.seed);
            return if file.closed {
                Admitted::Closed { retry_after_secs }
            } else {
                Admitted::Full { retry_after_secs }
            };
        }
        file.issued += 1;
        let id = asked.minted_under | file.issued;
        let admission = match file.held.get_key_value(asked.admission) {
            Some((admission, _)) => Arc::clone(admission),
            None => Arc::from(asked.admission),
        };
        let held = file.held.entry(Arc::clone(&admission)).or_default();
        let model = match held.orders.get_key_value(asked.model) {
            Some((model, _)) => Arc::clone(model),
            None => Arc::from(asked.model),
        };
        held.waiting += 1;
        held.orders
            .entry(Arc::clone(&model))
            .or_default()
            .insert((Reverse(asked.band), id));
        let wait = asked
            .wait_left
            .map_or(terms.queue_timeout, |left| left.min(terms.queue_timeout));
        let waiter = Arc::new(Waiter {
            end: AtomicU32::new(0),
            wake: Notify::new(),
            deadline: now + wait,
            seed: asked.seed,
            terms,
        });
        file.tickets.insert(
            id,
            Ticket {
                admission,
                model,
                band: asked.band,
                part: asked.part,
                pools: asked.pools,
                stands: Stands::Waiting,
                issued: now,
                counted: false,
                waiter,
            },
        );
        Admitted::Held {
            id,
            max_wait_micros: u32::try_from(wait.as_micros()).unwrap_or(u32::MAX),
        }
    }

    /// What the host of ticket `id` waits on: `None` where the ticket is
    /// on file no more.
    pub(crate) fn waiter(&self, id: u64) -> Option<Arc<Waiter>> {
        let file = self.file.lock();
        file.tickets
            .get(&id)
            .map(|ticket| Arc::clone(&ticket.waiter))
    }

    /// Whether ticket `id` stands turned and is a request's own: of its
    /// `model` and its `pools`, whichever admission the document in force
    /// names for the request. It is the test a request that hands a ticket
    /// back passes on ([`Self::admit`]), read here with nothing taken. The
    /// limits' step asks it ahead of the hold: the request of such a ticket
    /// was charged when it took the ticket, and every other request is the
    /// new arrival the hold takes it for.
    ///
    /// The admission's name is not asked, as that pass asks none: a request
    /// that had its turn behind an apply that names its admission otherwise
    /// is held by no admission again, and is charged by none again.
    pub(crate) fn turned_for(&self, id: u64, model: &str, pools: u8) -> bool {
        let file = self.file.lock();
        file.tickets.get(&id).is_some_and(|ticket| {
            matches!(ticket.stands, Stands::Turned(..))
                && *ticket.model == *model
                && ticket.pools == pools
        })
    }

    /// The host gives ticket `id` up, whatever its state: its client left,
    /// or its turn came and the host places its request no more. A call
    /// that is lent an earlier document than the file last heard put in
    /// force takes nothing off: the ticket ends at the upkeep, as one
    /// nobody waited on, on the rooms of the document in force.
    pub(crate) fn give_up(&self, id: u64, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        if rooms.number() < file.under {
            return;
        }
        if let Some(ticket) = file.leave(id) {
            file.left(&ticket, (TicketEnd::Client, now), rooms, now);
        }
    }

    /// The longest wait of ticket `id` passed: it leaves the file, and the
    /// answer is its refusal's hint, drawn from the range in force. `None`
    /// where the ticket waits no more: its turn came first, or it left.
    pub(crate) fn waited(&self, id: u64, rooms: &impl Rooms, now: Instant) -> Option<u16> {
        let mut file = self.file.lock();
        if file.tickets.get(&id)?.stands != Stands::Waiting {
            return None;
        }
        let ticket = file.leave(id)?;
        let end = (TicketEnd::Waited, ticket.waiter.deadline);
        file.left(&ticket, end, rooms, now);
        let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
        let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
        Some(terms.hint(ticket.waiter.seed))
    }

    /// Closes the step: every waiting ticket ends, with its retry hint,
    /// and no ticket is issued from here. The answer is how many ended, at
    /// the close that closes the step. A later close finds it closed and
    /// answers `None`. Every ticket on file is counted here, as
    /// closed: its host's give-up, which follows, counts none. A turn
    /// that no ask took up yet is counted too, by the wait that ran to
    /// it. It stands, and the ask that takes it up counts none. A ticket
    /// that a later document holds no more, where the file has not
    /// heard of that document yet, is counted under its admission's name
    /// ([`Rooms::unheld`]).
    pub(crate) fn close(&self, rooms: &impl Rooms, now: Instant) -> Option<usize> {
        let mut file = self.file.lock();
        let file = &mut *file;
        let first = !file.closed;
        file.closed = true;
        let mut ended = 0;
        for ticket in file.tickets.values_mut() {
            if ticket.stands == Stands::Closed {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            match &room {
                Some(room) => ticket.ended(room, TicketEnd::Closed, now),
                None if !ticket.counted => {
                    let waited = ticket.waited(now);
                    rooms.unheld(&ticket.admission, ticket.band, TicketEnd::Closed, waited);
                }
                None => {}
            }
            ticket.counted = true;
            if ticket.stands == Stands::Waiting {
                let terms = room.map_or(ticket.waiter.terms, |room| room.terms());
                let hint = u32::from(terms.hint(ticket.waiter.seed));
                ticket.stands = Stands::Closed;
                ticket.waiter.end(CLOSED | hint << 8);
                ended += 1;
            }
        }
        for (admission, model, pools) in file.orders() {
            if let Some(room) = rooms.room(&admission, &model, pools) {
                room.waits(false);
            }
        }
        for held in file.held.values_mut() {
            held.waiting = 0;
            held.orders.values_mut().for_each(BTreeSet::clear);
        }
        first.then_some(ended)
    }

    /// A later document is in force. A ticket keeps its place where that
    /// document's admission of its name still holds its band for its
    /// model, and the later lines decide its turn. Those lines count no
    /// worker until a request asks a list of the model: one such ticket a
    /// pass of the lines takes its turn with nothing booked, and its
    /// request has the list asked ([`Room::unlisted`]). Any other
    /// ticket's turn comes at once, with nothing booked: the later
    /// document decides its request and does not hold it. A turn that
    /// stood booked the lines that went. It names their room, so no call
    /// ends that booking on the later lines or hands it to a request of
    /// the later document ([`Stands::Turned`]). The orders are woken on
    /// the later document's rooms from here ([`File::under`]).
    ///
    /// The end of a ticket the later document holds no more is counted
    /// here, as a turn, under its admission's name ([`Rooms::unheld`]):
    /// that document's step of the name does not decide its request, and
    /// an ask that hands the ticket back later counts none. So is the end
    /// of a ticket whose turn stood and whose band the later document
    /// holds no more.
    pub(crate) fn applied(&self, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        let file = &mut *file;
        file.under = file.under.max(rooms.number());
        for ticket in file.tickets.values_mut() {
            if ticket.stands == Stands::Closed {
                continue;
            }
            let room = rooms.room(&ticket.admission, &ticket.model, ticket.pools);
            if room.is_some_and(|room| room.holds(ticket.band)) {
                continue;
            }
            if !ticket.counted {
                let waited = ticket.waited(now);
                rooms.unheld(&ticket.admission, ticket.band, TicketEnd::Turn, waited);
                ticket.counted = true;
            }
            if ticket.stands == Stands::Waiting {
                ticket.turn(now, None);
            }
        }
        let tickets = &file.tickets;
        for held in file.held.values_mut() {
            for order in held.orders.values_mut() {
                let before = order.len();
                order.retain(|(_, id)| {
                    tickets
                        .get(id)
                        .is_some_and(|ticket| ticket.stands == Stands::Waiting)
                });
                let left = u32::try_from(before - order.len()).unwrap_or(u32::MAX);
                held.waiting = held.waiting.saturating_sub(left);
            }
        }
        file.wake_all(rooms, now);
    }

    /// Room may have opened in any line: a load report landed. Each order
    /// that holds a ticket is woken on the room in force. A file that
    /// holds no ticket is read and left.
    pub(crate) fn reported(&self, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        if !file.tickets.is_empty() {
            file.wake_all(rooms, now);
        }
    }

    /// The upkeep's pass, once a second. A turn that no ask followed
    /// within a lease's dispatch deadline ends as abandoned, and its
    /// booking with it. A ticket nobody waited on ends that long behind
    /// its longest wait. Each order is then woken on the room in force:
    /// time is no event of a line. A pass that is lent an earlier
    /// document than the file last heard put in force changes nothing:
    /// the next one reads the document in force.
    pub(crate) fn sweep(&self, rooms: &impl Rooms, now: Instant) {
        let mut file = self.file.lock();
        if file.tickets.is_empty() || rooms.number() < file.under {
            return;
        }
        let stale = |ticket: &Ticket| {
            let since = match ticket.stands {
                Stands::Turned(at, _) => at,
                Stands::Waiting | Stands::Closed => ticket.waiter.deadline,
            };
            now.saturating_duration_since(since) >= DISPATCH_TTL
        };
        let gone: Vec<u64> = file
            .tickets
            .iter()
            .filter(|(_, ticket)| stale(ticket))
            .map(|(&id, _)| id)
            .collect();
        for id in gone {
            if let Some(ticket) = file.leave(id) {
                let end = match ticket.stands {
                    Stands::Turned(..) => TicketEnd::Abandoned,
                    Stands::Waiting | Stands::Closed => TicketEnd::Waited,
                };
                file.left(&ticket, (end, ticket.waiter.deadline), rooms, now);
            }
        }
        file.wake_all(rooms, now);
    }

    /// The tickets that wait now, by admission: the count each admission's
    /// cap is held against. A ticket whose turn came waits no more, taken
    /// up or not, and is not in it. A scrape's read, under the file's lock.
    pub(crate) fn waiting(&self) -> Vec<(Arc<str>, u32)> {
        let file = self.file.lock();
        let held = file.held.iter();
        held.map(|(admission, held)| (Arc::clone(admission), held.waiting))
            .collect()
    }
}

/// The document in force lends the lines its engine keeps for an
/// admission of the name and a model, where that admission holds requests
/// and the model's bindings name it: made where the model was not asked
/// under the document yet, so a ticket of an earlier document keeps its
/// place. Such lines count no worker until a list of the model is asked.
impl Rooms for InForce {
    type Room<'a> = Arc<Lines>;

    fn room(&self, admission: &str, model: &str, pools: u8) -> Option<Arc<Lines>> {
        let engine = self.spec.engine();
        let phase = if pools & DECODES == 0 {
            Phase::Single
        } else {
            Phase::Prefill
        };
        engine.admitted()?.room(engine, admission, model, phase)
    }

    fn number(&self) -> u64 {
        // A request that names its profile is decided under a document
        // of its own number, held beside the one in force: the file
        // reads both as that one.
        self.thread_keeps_under
    }

    fn unheld(&self, admission: &str, band: i32, end: TicketEnd, waited: Duration) {
        if let Some(admitted) = self.spec.engine().admitted() {
            admitted.ticket_ended(admission, band, end, waited);
        }
    }
}

/// A host's wait on a ticket, from the call that asks for it
/// ([`InProcess::turn_of`]). Dropped while it waits, polled or not, it
/// gives the ticket up: its host let the request go, as where its client
/// left.
struct Leaving {
    engine: &'static InProcess,
    id: u64,
    waits: bool,
}

impl Drop for Leaving {
    fn drop(&mut self) {
        if self.waits {
            self.engine.given_up(self.id);
        }
    }
}

impl InProcess {
    /// [`InProcess::turn`] for the ticket of number `id`. The wait
    /// stands from this call, and not from its first poll: the guard that
    /// gives the ticket up is made here, and the future answered holds
    /// it. So a wait dropped before any poll, as by a host whose other
    /// arm was ready first, gives the ticket up as any other does.
    pub(super) fn turn_of(&'static self, id: u64) -> impl Future<Output = Turn> {
        let waiter = self.tickets.waiter(id);
        let wait = Leaving {
            engine: self,
            id,
            waits: waiter.is_some(),
        };
        async move {
            // The guard whole is the future's own: named by a field
            // alone, the block would take that field and leave the guard
            // to end with this call.
            let mut wait = wait;
            let Some(waiter) = waiter else {
                return Turn::Now;
            };
            let ended = waiter.ended().await;
            wait.waits = false;
            match ended {
                Wait::Now => Turn::Now,
                Wait::Closed { retry_after_secs } => {
                    self.given_up(id);
                    Turn::Closed { retry_after_secs }
                }
                Wait::Late => match self.tickets.waited(id, &*self.in_force(), Instant::now()) {
                    Some(retry_after_secs) => Turn::Waited { retry_after_secs },
                    // Its turn came as its longest wait ran out.
                    None if waiter.read() == Some(Wait::Now) => Turn::Now,
                    None => Turn::Waited {
                        retry_after_secs: waiter.hint(),
                    },
                },
            }
        }
    }

    /// [`InProcess::give_up`] for the ticket of number `id`.
    pub(super) fn given_up(&self, id: u64) {
        self.tickets.give_up(id, &*self.in_force(), Instant::now());
    }

    /// [`InProcess::close_admission`]. The close that closes the step
    /// writes one line to the log, with the requests it refuses: the
    /// tickets it ended. It is written where the document in force turns
    /// an admission on, a close that refuses nobody too, and wherever
    /// the close ended a ticket. A close that ended none under a document
    /// with no admission is silent, and so is every later close.
    pub(super) fn close_tickets(&self) {
        let in_force = self.in_force();
        let Some(refused) = self.tickets.close(&*in_force, Instant::now()) else {
            return;
        };
        if refused > 0 || in_force.spec.engine().admitted().is_some() {
            info!(refused, "the admission step closed");
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/tickets/tests.rs"]
mod tests;
