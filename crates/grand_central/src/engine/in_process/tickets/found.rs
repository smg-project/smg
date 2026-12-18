//! The charge of the ticket this thread's limits' step last found as its request's own
//! ([`Tickets::own_under`](super::Tickets::own_under)). That step charges no such request, so
//! whatever ticket the ask files next, under any number, gives back only where the one found
//! would have ([`filed_under`]).

use std::cell::Cell;

use crate::store::GatewayId;

/// The word of a ticket whose request no term of the file charged: terms start at 1 and a host's
/// own word is not 0, so no ask's word matches it and its turn gives nothing back.
const UNCHARGED: u64 = 0;

/// A ticket the lookup found: its gateway and number, and the spec number and word it states.
#[derive(Clone, Copy)]
struct Found {
    gateway: GatewayId,
    id: u64,
    under: u64,
    filed_under: u64,
}

thread_local! {
    static FOUND: Cell<Option<Found>> = const { Cell::new(None) };
}

/// Keeps what the lookup of ticket `id` of `gateway` found: its `(under, filed_under)`, or none.
pub(super) fn keep(gateway: GatewayId, id: u64, found: Option<(u64, u64)>) {
    let found = found.map(|(under, filed_under)| Found {
        gateway,
        id,
        under,
        filed_under,
    });
    FOUND.set(found);
}

/// The word a ticket filed at spec `number` for an ask of `gateway` stating ticket `stated`
/// stands under: the ask's `minted_under`, unless this thread found `stated` charged under
/// another spec or term ([`UNCHARGED`]).
pub(super) fn filed_under(
    gateway: GatewayId,
    stated: Option<u64>,
    number: u64,
    minted_under: u64,
) -> u64 {
    match FOUND
        .get()
        .filter(|found| found.gateway == gateway && Some(found.id) == stated)
    {
        Some(found) if (found.under, found.filed_under) != (number, minted_under) => UNCHARGED,
        _ => minted_under,
    }
}
