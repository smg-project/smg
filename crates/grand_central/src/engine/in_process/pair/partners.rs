//! The host's partner lists define which workers pair. Convert worker identities to pool
//! positions for [`PartnerClasses::number_first`] so every caller uses the same pairing rule.

use std::{ptr, sync::Arc};

use smg_worker::identity::basic::{RuntimeType, Worker};

use crate::engine::framework::pair_classes::PartnerClasses;

type Workers = Arc<[Arc<dyn Worker>]>;

fn same(one: &Arc<dyn Worker>, other: &Arc<dyn Worker>) -> bool {
    ptr::addr_eq(Arc::as_ptr(one), Arc::as_ptr(other))
}

fn places(pool: &Workers, list: &Workers) -> Vec<u32> {
    if Arc::ptr_eq(pool, list) {
        return (0..pool.len() as u32).collect();
    }
    let mut listed = list.iter().peekable();
    let places: Vec<u32> = (0u32..)
        .zip(pool.iter())
        .filter(|(_, worker)| listed.next_if(|next| same(next, worker)).is_some())
        .map(|(place, _)| place)
        .collect();
    debug_assert_eq!(
        places.len(),
        list.len(),
        "a partner list in its pool's order"
    );
    places
}

struct Listed<'a> {
    list: &'a Workers,
    runtime: Option<RuntimeType>,
    places: Vec<u32>,
    first: Vec<u32>,
}

impl PartnerClasses {
    /// Builds classes in pool order. Call once per membership, never per request. This allocates
    /// and the work grows with the lists.
    ///
    /// `paired` must yield prefills with partners in `prefill_pool` order and each list in
    /// `decode_pool` order, using the same worker objects. Omitted prefills have no partners.
    /// Each sequence stops matching at the first worker outside its pool or out of order.
    /// - That decode and the rest of its list are ignored. With debug assertions this panics.
    /// - That prefill and the rest of `paired` get no partners in any build.
    ///
    /// With `first_on_runtime`, partners on the prefill's known runtime go first, ahead of
    /// unknown runtimes. No partner goes first if the flag is off or the prefill's runtime
    /// is unknown. Prefills sharing a list handle and runtime preference reuse pool positions.
    #[must_use]
    pub fn of_worker_lists<'a>(
        prefill_pool: &[Arc<dyn Worker>],
        decode_pool: &Arc<[Arc<dyn Worker>]>,
        paired: impl IntoIterator<Item = (&'a Arc<dyn Worker>, &'a Arc<[Arc<dyn Worker>]>)>,
        first_on_runtime: bool,
    ) -> Self {
        let runtime_of = |worker: &Arc<dyn Worker>| worker.metadata().spec.runtime_type;
        let mut lists: Vec<Listed<'a>> = Vec::new();
        let listed: Vec<(&Arc<dyn Worker>, usize)> = paired
            .into_iter()
            .map(|(prefill, list)| {
                let runtime =
                    Some(runtime_of(prefill)).filter(|own| first_on_runtime && own.is_specified());
                let known = lists
                    .iter()
                    .position(|held| Arc::ptr_eq(held.list, list) && held.runtime == runtime);
                let at = known.unwrap_or_else(|| {
                    let places = places(decode_pool, list);
                    // Every place names a decode, so `None` matches no runtime.
                    let on_it = |place: &u32| {
                        let decode = decode_pool.get(*place as usize);
                        decode.map(runtime_of) == runtime
                    };
                    let first = places.iter().copied().filter(on_it).collect();
                    lists.push(Listed {
                        list,
                        runtime,
                        places,
                        first,
                    });
                    lists.len() - 1
                });
                (prefill, at)
            })
            .collect();
        let mut paired = listed.iter().peekable();
        let partners = prefill_pool.iter().map(|worker| {
            let held = paired.next_if(|(prefill, _)| same(prefill, worker));
            held.map_or((&[][..], &[][..]), |&(_, list)| {
                (lists[list].places.as_slice(), lists[list].first.as_slice())
            })
        });
        Self::number_first(decode_pool.len(), partners)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/in_process/pair/partners/tests.rs"]
mod tests;
