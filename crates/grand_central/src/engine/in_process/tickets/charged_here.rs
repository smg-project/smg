use std::{cell::RefCell, mem, sync::Arc, thread, time::Instant};

use rustc_hash::FxHashMap;

#[cfg(any(test, feature = "controller"))]
use super::Stands;
use super::{
    Asked, Carried, Counts, GatewayId, Room, Rooms, SpareWaiters, Ticket, TicketEnd, Tickets,
    DISPATCH_TTL,
};
use crate::engine::framework::limits::Charged;

#[derive(Debug)]
pub(crate) struct Paid {
    pub(super) under: u64,
    pub(super) filed_under: u64,
    pub(super) cached: u32,
    pub(super) charged: Charged,
    pub(super) held_tokens: u32,
    issued: Instant,
    gateway: GatewayId,
    pub(super) admission: Arc<str>,
    band: i32,
    model: Arc<str>,
    pools: u8,
    /// When its turn came; `None` for a waiting ticket, which stands under its admission alone.
    turned: Option<Instant>,
    deadline: Instant,
    counts: Counts,
    /// Kept when its end is counted: a request whose turn came starved is never put out.
    starved: bool,
    /// Set on unwind-restored records whose admission decision was already counted once.
    unwound: bool,
}

impl Paid {
    pub(super) fn from_turned(ticket: Ticket, turned: Instant, spares: &mut SpareWaiters) -> Self {
        let deadline = ticket.waiter.deadline;
        spares.keep(ticket.waiter);
        Self {
            under: ticket.under,
            filed_under: ticket.filed_under,
            cached: ticket.charged_cached,
            charged: ticket.charged,
            held_tokens: ticket.held_tokens,
            issued: ticket.issued,
            gateway: ticket.gateway,
            admission: ticket.admission,
            band: ticket.stated,
            model: ticket.model,
            pools: ticket.pools,
            turned: Some(turned),
            deadline,
            counts: Counts::Nothing,
            starved: ticket.starved,
            unwound: false,
        }
    }

    pub(crate) fn carried(&self, seed: u64, adm: &str, now: Instant) -> Carried {
        let waited = self
            .turned
            .unwrap_or(now)
            .saturating_duration_since(self.issued);
        let charged = self.filed_under != super::UNCHARGED;
        let word = self.charged.only(*self.admission == *adm);
        Carried {
            seed,
            waited,
            held_tokens: self.held_tokens,
            under: Some(if charged {
                self.under
            } else {
                super::UNCHARGED
            }),
            charged: word.holding(self.cached),
        }
    }

    fn is_of(&self, gateway: GatewayId, admission: &str, model: &str, pools: u8) -> bool {
        let named = self.turned.is_some() || *self.admission == *admission;
        self.gateway == gateway && *self.model == *model && self.pools == pools && named
    }

    pub(super) fn owed(&self) -> bool {
        self.counts != Counts::Nothing
    }

    pub(super) fn returned(&self) -> bool {
        self.owed() || self.unwound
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
                charged: ticket.charged,
                held_tokens: ticket.held_tokens,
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
                unwound: false,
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
    ) -> Option<(u64, u64, Charged)> {
        let paid = self.0.get(&id)?;
        let c = paid.charged.only(*paid.admission == *admission);
        paid.is_of(gateway, admission, model, pools)
            .then_some((paid.under, paid.filed_under, c))
    }

    pub(super) fn held_tokens(&self, id: u64, gateway: GatewayId, model: &str) -> Option<u32> {
        let paid = self.0.get(&id)?;
        (paid.gateway == gateway && *paid.model == *model).then_some(paid.held_tokens)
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

    pub(super) fn turned_charged(
        &self,
        id: u64,
        admission: &str,
        model: &str,
        pools: u8,
    ) -> Option<(u64, u32, bool, Charged)> {
        let p = self.0.get(&id)?;
        let charged = p.filed_under != super::UNCHARGED;
        let word = p.charged.only(*p.admission == *admission);
        (p.turned.is_some() && p.is_of(GatewayId::LOCAL, "", model, pools))
            .then_some((p.under, p.cached, charged, word))
    }

    pub(super) fn take_cached(&mut self, id: u64) -> Option<u32> {
        self.0.get_mut(&id).map(|p| mem::replace(&mut p.cached, 0))
    }
}

thread_local! {
    /// Strict LIFO stack paired with `!Send` `Booking`: every [`push_taken`] is popped once by
    /// `Booking::end_turn` or `Booking::drop_turn` on the same thread.
    static TAKEN: RefCell<Vec<(Arc<Tickets>, u64, Paid)>> = const { RefCell::new(Vec::new()) };
}

pub(in crate::engine::in_process) fn push_taken(tickets: Arc<Tickets>, id: u64, paid: Paid) {
    TAKEN.with_borrow_mut(|s| s.push((tickets, id, paid)));
}

pub(in crate::engine::in_process) fn clear_taken_cached() {
    TAKEN.with_borrow_mut(|s| _ = s.last_mut().map(|(_, _, p)| p.cached = 0));
}
pub(in crate::engine::in_process) fn untrue_taken(r: &impl Rooms, now: u64) {
    let _ = TAKEN.with_borrow_mut(|s| {
        let (_, _, p) = s.last_mut()?;
        (p.charged.cached() != 0 && mem::replace(&mut p.cached, 0) != 0)
            .then(|| r.untrued(&p.admission, p.under, p.charged, now))
    });
}

pub(in crate::engine::in_process) fn pop_taken(restore: bool) {
    let popped = TAKEN.with_borrow_mut(Vec::pop);
    if let Some((t, id, mut p)) = popped.filter(|_| restore && thread::panicking()) {
        p.unwound = true;
        let mut file = t.file.lock();
        if !file.tickets.contains_key(&id) {
            file.charged_here.0.entry(id).or_insert(p);
        }
    }
}
