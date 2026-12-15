use std::{sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

use super::{Stands, Ticket, DISPATCH_TTL};
use crate::store::GatewayId;

/// What the takes of the lead kept of the tickets they dropped, read where the ticket is not on
/// file: a request that asks again with its number was charged on counters a take keeps. An
/// entry stays until its request asks again ([`Self::reclaim`]), its gateway releases it, or
/// its wait ends.
#[derive(Debug, Default)]
pub(super) struct ChargedHere(FxHashMap<u64, Charge>);

#[derive(Debug)]
struct Charge {
    gateway: GatewayId,
    admission: Arc<str>,
    model: Arc<str>,
    pools: u8,
    /// Granted: its turn is asked for under any admission, a waiting ticket under its own.
    granted: bool,
    under: u64,
    held_blocks: u16,
    /// Until when its request may still ask: the end of its wait, or of its turn's dispatch.
    until: Instant,
}

impl Charge {
    /// The spec number that charged the request, if `gateway` asks for it as
    /// [`super::Tickets::own_under`] reads a ticket on file.
    fn own_under(
        &self,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<u64> {
        let plan = *self.model == *model && self.pools == pools;
        let stands = self.granted || *self.admission == *admission;
        (self.gateway == gateway && plan && stands).then_some(self.under)
    }
}

impl ChargedHere {
    /// Adds each ticket of `tickets` a close did not end, and forgets the entries whose wait
    /// ended before `now`.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn keep(&mut self, tickets: &FxHashMap<u64, Ticket>, now: Instant) {
        self.expire(now);
        let open = tickets
            .iter()
            .filter(|(_, ticket)| ticket.stands != Stands::Closed);
        for (&id, ticket) in open {
            let (granted, until) = match ticket.stands {
                Stands::Turned(at, _) => (true, at + DISPATCH_TTL),
                Stands::Waiting | Stands::Closed => (false, ticket.waiter.deadline),
            };
            let charge = Charge {
                gateway: ticket.gateway,
                admission: Arc::clone(&ticket.admission),
                model: Arc::clone(&ticket.model),
                pools: ticket.pools,
                granted,
                under: ticket.under,
                held_blocks: ticket.held_blocks,
                until,
            };
            self.0.insert(id, charge);
        }
    }

    /// Forgets the entries whose wait ended before `now`.
    pub(super) fn expire(&mut self, now: Instant) {
        self.0.retain(|_, charge| charge.until > now);
    }

    /// The number of the spec that charged ticket `id`'s request, if `gateway` asks for it as
    /// [`super::Tickets::own_under`] reads a ticket on file.
    pub(super) fn own_under(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<u64> {
        let charge = self.0.get(&id)?;
        charge.own_under(gateway, admission, model, pools)
    }

    /// [`Self::own_under`] for a ticket that is filed again: the entry ends, and the new ticket
    /// states the spec number.
    pub(super) fn reclaim(
        &mut self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<u64> {
        let under = self.own_under(id, gateway, admission, model, pools)?;
        self.0.remove(&id);
        Some(under)
    }

    /// Ends the entry of ticket `id` that `gateway` holds.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn retire(&mut self, id: u64, gateway: GatewayId) {
        if self
            .0
            .get(&id)
            .is_some_and(|charge| charge.gateway == gateway)
        {
            self.0.remove(&id);
        }
    }

    /// [`super::Tickets::held_blocks`] for ticket `id`.
    pub(super) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let charge = self.0.get(&id)?;
        (charge.gateway == gateway && *charge.model == *model).then_some(charge.held_blocks)
    }
}
