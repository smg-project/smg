//! The peer a worker reads a cached prefix from, looked up as a request is sent to that worker.

use std::{cmp::Reverse, sync::Arc};

use kv_index::salt::request_content_hashes_with_seed;
use smg_worker::{identity::basic::Worker, worker::WorkerStatus};

use super::{
    overlap::{listed_id, set, unset},
    peer_groups::group_of,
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

/// How many holders one lookup answers with: the next is read only where the one ahead is down.
const KEPT: usize = 8;
const LOOKUPS: usize = 4;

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
        let listed = if model == registered {
            None
        } else {
            listed_id(reader, model)
        };
        let reads = spec.peer_reads_for(listed.as_deref().unwrap_or(registered));
        let least = reads.min_tokens;
        if tokens.len() < least as usize {
            return None;
        }
        let group = group_of(reads, reader)?;
        let index = self.affinity.index(registered)?;
        // Read ahead of the numbers, so one that is taken back meanwhile is found stale.
        let reused = index.numbers_reused();
        let rows = index.peers()?.read();
        let mut peers = rows.numbers(&group)?.to_vec();
        let own = index.worker_number(reader.url());
        if let Some(number) = own {
            unset(&mut peers, number as usize);
        }
        if peers.iter().all(|&word| word == 0) || !index.holds_a_block() {
            return None;
        }

        let size = self.affinity.block_size_under(spec, registered);
        let size = size.unwrap_or_else(|| spec.block_size()).max(1);
        let end = spec.max_block_hashes().saturating_mul(size as usize);
        let hashes = &tokens[..tokens.len().min(end)];
        let hashes = request_content_hashes_with_seed(hashes, size as usize, seeds.event);
        let hashes: Vec<u64> = hashes.into_iter().map(|hash| hash.0).collect();
        let mut draw = Draw::new(fresh_seed());
        let mut deepest = |within: &[u64], cap: usize| {
            let mut kept = Vec::with_capacity(cap);
            let mut below = |under: u32| draw.below(under as usize) as u32;
            index.deepest_into(&hashes, size, within, cap, &mut below, &mut kept);
            // They come in no order, and equally deep holders share the reads.
            for last in (1..kept.len()).rev() {
                kept.swap(last, draw.below(last + 1));
            }
            kept.sort_by_key(|&(_, depth)| Reverse(depth));
            kept
        };

        let mut held = 0;
        if let Some(number) = own {
            let mut alone = vec![0; number as usize / 64 + 1];
            set(&mut alone, number as usize);
            held = deepest(&alone, 1).first().map_or(0, |&(_, depth)| depth);
        }
        let past = |depth: u32| depth.saturating_sub(held).saturating_mul(size);
        if past(hashes.len() as u32) < least {
            return None;
        }

        let readable = |number: u32| {
            let address = rows.address(number).filter(|&at| at != reader.url())?;
            let holder = worker_at(address)?;
            let holds = matches!(
                holder.status(),
                WorkerStatus::Ready | WorkerStatus::Draining
            );
            let peer = holder.metadata().peer_prefix.as_ref()?;
            holds.then(|| Arc::clone(&peer.endpoint))
        };
        for _ in 0..LOOKUPS {
            let kept = deepest(&peers, KEPT);
            for &(number, depth) in &kept {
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
            if kept.len() < KEPT {
                break;
            }
        }
        None
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_source/tests.rs"]
mod tests;
