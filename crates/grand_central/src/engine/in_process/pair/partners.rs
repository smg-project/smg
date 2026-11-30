//! The pair classes of two pools, from a host's partner lists of workers.
//!
//! A host that pairs its workers by their own objects holds, for each
//! prefill with a partner, the list of the decodes that prefill pairs with.
//! A pair decision reads a class on each worker's record and a table of
//! the classes that pair ([`PartnerClasses`]). This module turns the
//! host's lists into the places the numbering takes
//! ([`PartnerClasses::number_first`]), so the pairing rule is written once,
//! in the host's lists, whoever places the pair.

use std::{ptr, sync::Arc};

use smg_worker::identity::basic::{RuntimeType, Worker};

use crate::engine::framework::pair_classes::PartnerClasses;

/// A list of workers as a host holds it: a pool, or one prefill's
/// partners.
type Workers = Arc<[Arc<dyn Worker>]>;

/// Whether two handles name one worker object.
fn same(one: &Arc<dyn Worker>, other: &Arc<dyn Worker>) -> bool {
    ptr::addr_eq(Arc::as_ptr(one), Arc::as_ptr(other))
}

/// The places in `pool` of the workers of `list`, which holds workers of
/// `pool` in the pool's order. A list that does not is read up to its
/// first worker out of that order ([`PartnerClasses::of_worker_lists`]).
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

/// One partner list as the prefills of one runtime hold it.
struct Listed<'a> {
    list: &'a Workers,
    /// The runtime its prefills are paired on first, where they have one.
    runtime: Option<RuntimeType>,
    /// The list's places in the decode pool.
    places: Vec<u32>,
    /// Those of the places whose decode is on `runtime`.
    first: Vec<u32>,
}

impl PartnerClasses {
    /// The classes of two pools of worker objects, in each pool's order,
    /// from the partner list of each prefill that has a partner, with the
    /// partners each prefill is paired with first.
    ///
    /// `paired` yields the prefills of `prefill_pool` that have a partner,
    /// in the pool's order, each with its list: the decodes of
    /// `decode_pool` it pairs with, in that pool's order. Prefills may
    /// share one list by its handle: a list is turned into places once,
    /// however many prefills hold it. A prefill of the pool that `paired`
    /// leaves out pairs with nobody.
    ///
    /// Under `first_on_runtime` a prefill of a known runtime is paired
    /// first with its partners on that runtime: a pair on one known
    /// runtime goes ahead of a pair with a worker whose runtime is
    /// unknown. Otherwise no first partner is stated, and none is for a
    /// prefill of no known runtime.
    ///
    /// The lists are the caller's word, and nothing here mends them. A
    /// list is read up to its first worker that is not of the decode pool
    /// or stands out of the pool's order: that worker and every one behind
    /// it are left out, and a build with debug assertions stops there. A
    /// prefill `paired` yields that is not of the prefill pool, or out of
    /// the pool's order, ends the pairs in every build: it and every
    /// prefill behind it pair with nobody.
    ///
    /// Called once a membership, never at a request: it allocates, and its
    /// work grows with the lists.
    #[must_use]
    pub fn of_worker_lists<'a>(
        prefill_pool: &[Arc<dyn Worker>],
        decode_pool: &Arc<[Arc<dyn Worker>]>,
        paired: impl IntoIterator<Item = (&'a Arc<dyn Worker>, &'a Arc<[Arc<dyn Worker>]>)>,
        first_on_runtime: bool,
    ) -> Self {
        let runtime_of = |worker: &Arc<dyn Worker>| worker.metadata().spec.runtime_type;
        let mut lists: Vec<Listed<'a>> = Vec::new();
        // Each prefill with a partner, with its list's place in `lists`.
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
                    // A place is a decode of the pool, so no decode's
                    // runtime equals a prefill's that has none.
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
        // `listed` holds the prefills that have a partner, in the pool's
        // order: every other prefill of the pool pairs with nobody.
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
