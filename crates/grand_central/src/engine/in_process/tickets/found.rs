//! The ticket this thread's limits' step last found as its request's own. That step charges no
//! such request, so whatever ticket the ask files next gives back only where the one found would
//! have ([`filed_under`]).

use std::cell::Cell;

use super::super::Loaded;
use crate::{engine::framework::limits::Charged, store::GatewayId};

/// The word of a ticket whose request no term of the file charged: terms start at 1 and a host's
/// own word is not 0, so no ask's word matches it and its turn gives nothing back.
pub(crate) const UNCHARGED: u64 = 0;

#[derive(Clone, Copy)]
struct Found {
    gateway: GatewayId,
    id: u64,
    under: u64,
    filed_under: u64,
    charged: Charged,
}

thread_local! {
    static FOUND: Cell<Option<Found>> = const { Cell::new(None) };
    static CHARGED: Cell<Option<(u64, u64, Charged)>> = const { Cell::new(None) };
}
pub(in crate::engine::in_process) struct ChargedScope(Option<(u64, u64, Charged)>);
impl Drop for ChargedScope {
    fn drop(&mut self) {
        CHARGED.set(self.0);
    }
}
pub(crate) fn keep_charged(own: Loaded<'_, '_>, s: u64, w: Charged) -> ChargedScope {
    let u = own.document.thread_keeps_under;
    ChargedScope(CHARGED.replace(w.is_first().then_some((u, s, w))))
}
pub(in crate::engine::in_process) fn take_charged(seed: u64) -> Option<(u64, Charged)> {
    let (u, _, w) = CHARGED.get().filter(|&(_, s, _)| s == seed)?;
    CHARGED.set(None);
    Some((u, w))
}

pub(super) fn keep(gateway: GatewayId, id: u64, found: Option<(u64, u64, Charged)>) {
    let found = found.map(|(under, filed_under, charged)| Found {
        gateway,
        id,
        under,
        filed_under,
        charged,
    });
    FOUND.set(found);
}

pub(super) fn filed_under(
    gateway: GatewayId,
    stated: Option<u64>,
    number: u64,
    minted_under: u64,
    seed: u64,
) -> (u64, Charged) {
    let c = || take_charged(seed).map_or(Charged::NONE, |(u, w)| w.only(u == number));
    match FOUND
        .get()
        .filter(|found| found.gateway == gateway && Some(found.id) == stated)
    {
        Some(f) if (f.under, f.filed_under) != (number, minted_under) => (UNCHARGED, Charged::NONE),
        Some(f) => (minted_under, f.charged),
        None => (minted_under, c()),
    }
}
