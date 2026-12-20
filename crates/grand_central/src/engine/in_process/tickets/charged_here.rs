use std::{mem, sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

use super::{Asked, Counts, GatewayId, Room, Rooms, TicketEnd, DISPATCH_TTL};
#[cfg(any(test, feature = "controller"))]
use super::{Stands, Ticket};

#[derive(Debug)]
pub(super) struct Paid {
    pub(super) under: u64,
    pub(super) filed_under: u64,
    pub(super) cached: u32,
    pub(super) held_blocks: u16,
    issued: Instant,
    gateway: GatewayId,
    admission: Arc<str>,
    band: i32,
    model: Arc<str>,
    pools: u8,
    /// When its turn came; `None` for a waiting ticket, which stands under its admission alone.
    turned: Option<Instant>,
    deadline: Instant,
    counts: Counts,
    /// Kept when its end is counted: a request whose turn came starved is never put out.
    starved: bool,
}

impl Paid {
    fn is_of(&self, gateway: GatewayId, admission: &str, model: &str, pools: u8) -> bool {
        let named = self.turned.is_some() || *self.admission == *admission;
        self.gateway == gateway && *self.model == *model && self.pools == pools && named
    }

    pub(super) fn owed(&self) -> bool {
        self.counts != Counts::Nothing
    }

    pub(super) fn starved(&self) -> bool {
        self.starved
    }

    fn since(&self) -> Instant {
        self.turned.unwrap_or(self.deadline)
    }

    /// Every end of a dropped ticket is counted here, once.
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

/// Charges of the tickets the takes of the lead dropped: they were charged on counters that outlive
/// a take, so asked again they are charged no second time.
#[derive(Debug, Default)]
pub(super) struct ChargedHere(FxHashMap<u64, Paid>);

impl ChargedHere {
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

    pub(super) fn applied(&mut self, rooms: &impl Rooms, now: Instant) {
        self.expire(rooms, now);
        for paid in self.0.values_mut() {
            let room = rooms.room(&paid.admission, &paid.model, paid.pools);
            if !room.is_some_and(|room| room.holds(paid.band)) {
                paid.ended(rooms, TicketEnd::Turn, now);
            }
        }
    }

    /// The gateway gave request `id` up, counted as `end`: its charge is no one's to claim.
    #[cfg(feature = "controller")]
    pub(super) fn release(
        &mut self,
        id: u64,
        gateway: GatewayId,
        end: TicketEnd,
        rooms: &impl Rooms,
        now: Instant,
    ) {
        if self.0.get(&id).is_none_or(|paid| paid.gateway != gateway) {
            return;
        }
        if let Some(mut paid) = self.0.remove(&id) {
            let until = if end == TicketEnd::Waited {
                paid.deadline.min(now)
            } else {
                now
            };
            paid.ended(rooms, end, until);
        }
    }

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

    pub(super) fn holds(&self, id: u64) -> bool {
        self.0.contains_key(&id)
    }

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

    pub(super) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let paid = self.0.get(&id)?;
        (paid.gateway == gateway && *paid.model == *model).then_some(paid.held_blocks)
    }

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
