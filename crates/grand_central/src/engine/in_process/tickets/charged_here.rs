use std::{sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

use super::{Asked, GatewayId, Stands, Ticket, DISPATCH_TTL};

/// What a request paid on this replica's counters, as its dropped ticket stated it.
#[derive(Debug)]
pub(super) struct Paid {
    /// The number of the spec whose limits charged the request ([`Ticket::under`]).
    pub(super) under: u64,
    pub(super) cached: u32,
    held_blocks: u16,
    gateway: GatewayId,
    /// The admission a waiting ticket stood in; `None` for a granted one, which stands under any.
    admission: Option<Arc<str>>,
    model: Arc<str>,
    pools: u8,
    /// From when the sweep would have counted the ticket's age ([`Ticket::stale_since`]).
    since: Instant,
}

impl Paid {
    /// Whether `gateway` asks for this request as `Tickets::own_under` reads a ticket on file.
    fn is_of(&self, gateway: GatewayId, admission: &str, model: &str, pools: u8) -> bool {
        let named = self
            .admission
            .as_deref()
            .is_none_or(|stood| stood == admission);
        self.gateway == gateway && *self.model == *model && self.pools == pools && named
    }
}

/// The charges of the tickets the takes of the lead dropped, by number: those requests were
/// charged on counters that outlive a take, so asked again they are charged no second time. An
/// entry goes when its request is answered again, or at a take once the sweep would have ended
/// its ticket ([`DISPATCH_TTL`]).
#[derive(Debug, Default)]
pub(super) struct ChargedHere(FxHashMap<u64, Paid>);

impl ChargedHere {
    /// Drops the entries past their ticket's end, then adds the charge of each ticket on file
    /// that the close did not end.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn keep(&mut self, tickets: &FxHashMap<u64, Ticket>, now: Instant) {
        self.0
            .retain(|_, paid| now.saturating_duration_since(paid.since) < DISPATCH_TTL);
        let paid = |(&id, ticket): (&u64, &Ticket)| {
            let admission = match ticket.stands {
                Stands::Waiting => Some(Arc::clone(&ticket.admission)),
                Stands::Turned(..) => None,
                Stands::Closed => return None,
            };
            let paid = Paid {
                under: ticket.under,
                cached: ticket.charged_cached,
                held_blocks: ticket.held_blocks,
                gateway: ticket.gateway,
                admission,
                model: Arc::clone(&ticket.model),
                pools: ticket.pools,
                since: ticket.stale_since(),
            };
            Some((id, paid))
        };
        self.0.extend(tickets.iter().filter_map(paid));
    }

    /// The number of the spec that charged request `id`, if its dropped ticket was `gateway`'s
    /// for this admission, model and pools.
    pub(super) fn under(
        &self,
        id: u64,
        gateway: GatewayId,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<u64> {
        let paid = self.0.get(&id)?;
        paid.is_of(gateway, admission, model, pools)
            .then_some(paid.under)
    }

    /// The count of held blocks the dropped ticket `id` kept, as `Tickets::held_blocks` reads
    /// a ticket on file.
    pub(super) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let paid = self.0.get(&id)?;
        (paid.gateway == gateway && *paid.model == *model).then_some(paid.held_blocks)
    }

    /// The charge of the request `asked` states, as [`Self::under`], leaving the record: the
    /// request's answer carries it.
    pub(super) fn take(&mut self, id: u64, asked: &Asked<'_>) -> Option<Paid> {
        if self.0.is_empty() {
            return None;
        }
        self.under(id, asked.gateway, asked.admission, asked.model, asked.pools)?;
        self.0.remove(&id)
    }
}
