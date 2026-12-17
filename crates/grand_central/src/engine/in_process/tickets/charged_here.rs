use std::{mem, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

#[cfg(any(test, feature = "controller"))]
use super::Stands;
use super::{Asked, Counts, GatewayId, Room, Rooms, Ticket, TicketEnd, DISPATCH_TTL};

/// What a request paid on this replica's counters, as its dropped ticket stated it, and what
/// that ticket's end still counts.
#[derive(Debug)]
pub(super) struct Paid {
    /// The number of the spec whose limits charged the request ([`Ticket::under`]).
    pub(super) under: u64,
    /// The word of the ask that filed the ticket ([`Ticket::filed_under`]).
    pub(super) filed_under: u64,
    pub(super) cached: u32,
    pub(super) held_blocks: u16,
    /// When the ticket was issued: the wait its end counts runs from here.
    issued: Instant,
    gateway: GatewayId,
    admission: Arc<str>,
    /// The band the request stated, under which its end is counted.
    band: i32,
    model: Arc<str>,
    pools: u8,
    /// When its turn came; `None` for a waiting ticket, which stands under its admission alone.
    turned: Option<Instant>,
    deadline: Instant,
    /// What its end still counts; [`Counts::Nothing`] once counted.
    counts: Counts,
    /// Kept when its end is counted: a request whose turn came starved is never put out.
    starved: bool,
}

impl Paid {
    /// Carries the charge and wait history of a booked turn whose pool lost its free workers
    /// before the request returned, so the ticket can be re-admitted without double-counting.
    pub(super) fn from_stale(ticket: &Ticket) -> Self {
        Self {
            under: ticket.under,
            filed_under: ticket.filed_under,
            cached: ticket.charged_cached,
            held_blocks: ticket.held_blocks,
            issued: ticket.issued,
            gateway: ticket.gateway,
            admission: Arc::clone(&ticket.admission),
            band: ticket.stated,
            model: Arc::clone(&ticket.model),
            pools: ticket.pools,
            turned: None,
            deadline: ticket.waiter.deadline,
            counts: ticket.counts,
            starved: ticket.starved,
        }
    }

    /// Whether `gateway` asks for this request as `Tickets::own_under` reads a ticket on file.
    fn is_of(&self, gateway: GatewayId, admission: &str, model: &str, pools: u8) -> bool {
        let named = self.turned.is_some() || *self.admission == *admission;
        self.gateway == gateway && *self.model == *model && self.pools == pools && named
    }

    /// Whether this replica still owes the ticket's end: [`ChargedHere::applied`] counts it
    /// where a later spec holds the ticket no more.
    pub(super) fn owed(&self) -> bool {
        self.counts != Counts::Nothing
    }

    /// Whether its request's turn came starved ([`Ticket::starved`]).
    pub(super) fn starved(&self) -> bool {
        self.starved
    }

    /// From when the sweep would have counted the ticket's age ([`Ticket::stale_since`]).
    fn since(&self) -> Instant {
        self.turned.unwrap_or(self.deadline)
    }

    /// Counts the ticket's end by `end`, its wait running to its turn or to `until`, unless it
    /// was counted already: every end of a dropped ticket is counted here, once.
    pub(super) fn ended(&mut self, rooms: &impl Rooms, end: TicketEnd, until: Instant) {
        let counts = mem::replace(&mut self.counts, Counts::Nothing);
        if counts == Counts::Nothing {
            return;
        }
        let waited = self
            .turned
            .unwrap_or(until)
            .saturating_duration_since(self.issued);
        rooms.unheld(&self.admission, self.band, counts.end_as(end), waited);
    }
}

/// The charges of the tickets the takes of the lead dropped, by number: those requests were
/// charged on counters that outlive a take, so asked again they are charged no second time. An
/// entry goes when its gateway asks again or gives it up, or when the sweep would have ended
/// its ticket ([`DISPATCH_TTL`]). Its ticket's end is counted once: as the ticket its request
/// files again, at a spec that holds it no more, or else when the entry goes.
#[derive(Debug, Default)]
pub(super) struct ChargedHere(FxHashMap<u64, Paid>);

impl ChargedHere {
    /// Adds the charge of each ticket on file that the close did not end, then drops the
    /// entries past their ticket's end.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn keep(
        &mut self,
        tickets: &FxHashMap<u64, Ticket>,
        rooms: &impl Rooms,
        now: Instant,
    ) {
        let paid = |(&id, ticket): (&u64, &Ticket)| {
            let turned = match ticket.stands {
                Stands::Waiting => None,
                Stands::Turned(at, _) => Some(at),
                Stands::Closed => return None,
            };
            let paid = Paid {
                under: ticket.under,
                filed_under: ticket.filed_under,
                cached: ticket.charged_cached,
                held_blocks: ticket.held_blocks,
                issued: ticket.issued,
                gateway: ticket.gateway,
                admission: Arc::clone(&ticket.admission),
                band: ticket.stated,
                model: Arc::clone(&ticket.model),
                pools: ticket.pools,
                turned,
                deadline: ticket.waiter.deadline,
                counts: ticket.counts,
                starved: ticket.starved,
            };
            Some((id, paid))
        };
        self.0.extend(tickets.iter().filter_map(paid));
        self.expire(rooms, now);
    }

    /// Drops the entries whose ticket the sweep would have ended, and counts each end as the
    /// sweep does.
    pub(super) fn expire(&mut self, rooms: &impl Rooms, now: Instant) {
        self.0.retain(|_, paid| {
            let live = now.saturating_duration_since(paid.since()) < DISPATCH_TTL;
            if !live {
                let end = if paid.turned.is_some() {
                    TicketEnd::Abandoned
                } else {
                    TicketEnd::Waited
                };
                paid.ended(rooms, end, paid.deadline);
            }
            live
        });
    }

    /// Counts as a turn the end of each entry whose admission `rooms` no longer holds at its
    /// band, as `Tickets::applied` does a ticket's on file. The entry keeps its charge and its
    /// starved turn. An entry the sweep would have ended goes first, ended as the sweep does.
    pub(super) fn applied(&mut self, rooms: &impl Rooms, now: Instant) {
        self.expire(rooms, now);
        for paid in self.0.values_mut() {
            let room = rooms.room(&paid.admission, &paid.model, paid.pools);
            if !room.is_some_and(|room| room.holds(paid.band)) {
                paid.ended(rooms, TicketEnd::Turn, now);
            }
        }
    }

    /// The gateway gave request `id` up: its charge is no one's to claim.
    #[cfg(feature = "controller")]
    pub(super) fn release(
        &mut self,
        id: u64,
        gateway: GatewayId,
        rooms: &impl Rooms,
        now: Instant,
    ) {
        if self.0.get(&id).is_none_or(|paid| paid.gateway != gateway) {
            return;
        }
        if let Some(mut paid) = self.0.remove(&id) {
            paid.ended(rooms, TicketEnd::Client, now);
        }
    }

    /// `gateway` holds nothing: the charges of its requests go.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn release_all(&mut self, gateway: GatewayId, rooms: &impl Rooms, now: Instant) {
        self.0.retain(|_, paid| {
            let others = paid.gateway != gateway;
            if !others {
                paid.ended(rooms, TicketEnd::Client, now);
            }
            others
        });
    }

    /// Whether `id` is an entry's number: no new ticket is filed under it.
    pub(super) fn holds(&self, id: u64) -> bool {
        self.0.contains_key(&id)
    }

    /// The number of the spec that charged request `id` and the word of the ask that filed its
    /// dropped ticket, if the ticket was `gateway`'s for this admission, model and pools.
    pub(super) fn under(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<(u64, u64)> {
        let paid = self.0.get(&id)?;
        paid.is_of(gateway, admission, model, pools)
            .then_some((paid.under, paid.filed_under))
    }

    /// The count of held blocks the dropped ticket `id` kept, as `Tickets::held_blocks` reads
    /// a ticket on file.
    pub(super) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let paid = self.0.get(&id)?;
        (paid.gateway == gateway && *paid.model == *model).then_some(paid.held_blocks)
    }

    /// The charge of the request `asked` states, as [`Self::under`]. Its gateway's ask answers
    /// the entry: an entry of another request ends as given up, as a ticket on file does.
    pub(super) fn take(
        &mut self,
        id: u64,
        asked: &Asked<'_>,
        rooms: &impl Rooms,
        now: Instant,
    ) -> Option<Paid> {
        if self.0.get(&id)?.gateway != asked.gateway {
            return None;
        }
        let mut paid = self.0.remove(&id)?;
        if paid.is_of(asked.gateway, asked.admission, asked.model, asked.pools) {
            return Some(paid);
        }
        paid.ended(rooms, TicketEnd::Client, now);
        None
    }
}
