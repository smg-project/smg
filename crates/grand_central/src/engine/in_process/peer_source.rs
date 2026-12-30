//! The peer a worker reads a cached prefix from, looked up as a request is sent to that worker.

use std::sync::Arc;

use kv_index::salt::request_content_hashes_with_seed;
use smg_worker::identity::basic::Worker;

use super::{
    overlap::{set, unset, NUMBERS},
    peer_groups::{group_of, is_up},
    InProcess,
};
use crate::{engine::HashSeeds, fresh_seed, Draw};

/// Where a worker may read the part of a cached prefix it does not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PeerSource {
    pub endpoint: Arc<str>,
    /// How many tokens of the prompt the holder has past the worker's own share.
    pub tokens: u32,
}

impl PeerSource {
    #[must_use]
    pub const fn new(endpoint: Arc<str>, tokens: u32) -> Self {
        Self { endpoint, tokens }
    }
}

/// How many holders a request looks at. The groups are told of a change behind it, so the first of
/// them may have gone down or moved since.
const TRIES: usize = 4;

impl InProcess {
    /// The peer for `reader`, the worker that computes the prompt `tokens` of a request for `model`:
    /// of `reader`'s group, the worker that holds the most of it past `reader`'s own share.
    /// `worker_at` reads the registry by address.
    pub fn peer_source(
        &self,
        reader: &dyn Worker,
        model: &str,
        tokens: &[u32],
        seeds: HashSeeds,
        worker_at: impl Fn(&str) -> Option<Arc<dyn Worker>>,
    ) -> Option<PeerSource> {
        let document = self.in_force();
        // The settings are the model's that the request names, and the index is its workers' own.
        let (spec, registered) = (&document.spec, reader.model_id());
        let named = if model == registered {
            None
        } else {
            reader.canonical_model_id(model)
        };
        let reads = spec.peer_reads_for(named.as_deref().unwrap_or(registered));
        let least = reads.min_tokens;
        if tokens.len() < least as usize {
            return None;
        }
        let mut group = group_of(reads, reader, None)?;
        let index = self.affinity.index(registered)?;
        // Read ahead of the numbers, so one that is taken back meanwhile is found stale.
        let reused = index.numbers_reused();
        let rows = index.peers()?.read();
        let own = index.worker_number(reader.url());
        // One that joined under other `shadow`s or labels may be on either side by now.
        if let Some(sets) = spec.copied_sets() {
            group.side = Some(rows.side(own?, reader).filter(|side| side.0 == sets)?);
        }
        let mut peers = rows.numbers(&group)?.to_vec();
        if let Some(number) = own {
            unset(&mut peers, number as usize);
        }
        let numbered = own.is_none_or(|number| (number as usize) < NUMBERS);
        if !numbered || peers.iter().all(|&word| word == 0) || !index.holds_a_block() {
            return None;
        }

        let size = self.affinity.block_size_under(spec, registered);
        let size = size.unwrap_or_else(|| spec.block_size()).max(1);
        let end = spec.max_block_hashes().saturating_mul(size as usize);
        let hashes = &tokens[..tokens.len().min(end)];
        let hashes = request_content_hashes_with_seed(hashes, size as usize, seeds.event);
        let hashes: Vec<u64> = hashes.into_iter().map(|hash| hash.0).collect();
        let mut draw = Draw::new(fresh_seed());
        // Of equally deep holders the index draws one, so that they share the reads.
        let mut deepest = |within: &[u64]| {
            let mut kept = Vec::with_capacity(1);
            let mut below = |under: u32| draw.below(under as usize) as u32;
            index.deepest_into(&hashes, size, within, 1, &mut below, &mut kept);
            kept.first().copied()
        };

        let mut held = 0;
        if let Some(number) = own {
            let mut alone = vec![0; number as usize / 64 + 1];
            set(&mut alone, number as usize);
            held = deepest(&alone).map_or(0, |(_, depth)| depth);
        }
        let past = |depth: u32| depth.saturating_sub(held).saturating_mul(size);
        if past(hashes.len() as u32) < least {
            return None;
        }

        let readable = |number: u32| {
            let address = rows.address(number).filter(|&at| at != reader.url())?;
            let holder = worker_at(address)?;
            let side = rows.side(number, &*holder);
            let stays = is_up(&*holder) && group_of(reads, &*holder, side).as_ref() == Some(&group);
            let peer = holder.metadata().peer_prefix.as_ref()?;
            stays.then(|| Arc::clone(&peer.endpoint))
        };
        for _ in 0..TRIES {
            let (number, depth) = deepest(&peers)?;
            let tokens = past(depth);
            if tokens < least {
                return None;
            }
            if let Some(endpoint) = readable(number) {
                let stands = index.numbers_reused() == reused;
                return stands.then(|| PeerSource::new(endpoint, tokens));
            }
            unset(&mut peers, number as usize);
        }
        None
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_source/tests.rs"]
mod tests;
