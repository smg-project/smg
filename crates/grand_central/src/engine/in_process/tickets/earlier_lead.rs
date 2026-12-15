use std::{sync::Arc, time::Instant};

use rustc_hash::FxHashMap;

use crate::store::GatewayId;

/// The tickets a take of the lead dropped, kept for as long as their requests may still wait:
/// a request that asks again with its number is the one its ticket was issued to. It was
/// charged on counters a take keeps, and its ticket kept the count of its first estimate.
#[derive(Debug, Default)]
pub(super) struct EarlierLead(FxHashMap<u64, Kept>);

#[derive(Debug)]
pub(super) struct Kept {
    gateway: GatewayId,
    admission: Arc<str>,
    model: Arc<str>,
    pools: u8,
    /// Granted: its turn is asked for under any admission, a waiting ticket under its own.
    granted: bool,
    under: u64,
    held_blocks: u16,
    /// The end of the wait its ticket was given.
    until: Instant,
}

impl Kept {
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn new(
        (gateway, granted): (GatewayId, bool),
        (admission, model, pools): (&Arc<str>, &Arc<str>, u8),
        (under, held_blocks): (u64, u16),
        until: Instant,
    ) -> Self {
        Self {
            gateway,
            admission: Arc::clone(admission),
            model: Arc::clone(model),
            pools,
            granted,
            under,
            held_blocks,
            until,
        }
    }
}

impl EarlierLead {
    /// Adds the tickets of a take, and forgets those whose wait ended before `now`.
    #[cfg(any(test, feature = "controller"))]
    pub(super) fn keep(&mut self, now: Instant, dropped: impl IntoIterator<Item = (u64, Kept)>) {
        self.0.retain(|_, kept| kept.until > now);
        self.0.extend(dropped);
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
        let kept = self.0.get(&id)?;
        let plan = *kept.model == *model && kept.pools == pools;
        let stands = kept.granted || *kept.admission == *admission;
        (kept.gateway == gateway && plan && stands).then_some(kept.under)
    }

    /// [`Self::own_under`] for a ticket that is filed again: the record gives it up, and
    /// the new ticket holds what it kept.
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

    /// The count ticket `id` kept, as [`super::Tickets::held_blocks`] reads a ticket on file.
    pub(super) fn held_blocks(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u16> {
        let kept = self.0.get(&id)?;
        (kept.gateway == gateway && *kept.model == *model).then_some(kept.held_blocks)
    }
}
