//! The peer a worker reads a cached prefix from, looked up as a request is sent to that worker.

use std::{cmp::Reverse, sync::Arc};

use kv_index::salt::request_content_hashes_with_seed;
use smg_worker::{identity::basic::Worker, worker::WorkerStatus};

use super::InProcess;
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

/// The holders one lookup answers with. One that cannot be read is left out of the next lookup, so
/// a request looks at `KEPT * LOOKUPS` holders at the most, whatever the size of the pool.
const KEPT: usize = 8;
const LOOKUPS: usize = 4;

/// A set of index numbers: the chain index hands out 1,024 at the most.
struct Numbers([u64; 16]);

impl Numbers {
    fn only(number: u32) -> Self {
        let mut numbers = Self([0; 16]);
        if let Some(word) = numbers.0.get_mut(number as usize / 64) {
            *word |= 1 << (number % 64);
        }
        numbers
    }

    fn leave_out(&mut self, number: u32) {
        if let Some(word) = self.0.get_mut(number as usize / 64) {
            *word &= !(1 << (number % 64));
        }
    }
}

impl InProcess {
    /// The peer for `reader`, the worker that computes the prompt `tokens`: the worker that holds
    /// the most of it past `reader`'s own share. `worker_at` reads the registry by address.
    pub fn peer_source(
        &self,
        reader: &dyn Worker,
        tokens: &[u32],
        seeds: HashSeeds,
        worker_at: impl Fn(&str) -> Option<Arc<dyn Worker>>,
    ) -> Option<PeerSource> {
        let own = reader.metadata().peer_prefix.as_ref()?;
        let document = self.in_force();
        let (spec, model) = (&document.spec, reader.model_id());
        let reads = spec.peer_reads_for(model);
        let least = reads.min_tokens;
        if !reads.enabled || tokens.len() < least as usize {
            return None;
        }
        let domain = match &reads.domain_label {
            Some(key) => Some((key, reader.metadata().spec.labels.get(key)?)),
            None => None,
        };
        let index = self.affinity.index(model)?;
        if !index.holds_a_block() {
            return None;
        }

        // Read ahead of the numbers, so one that is taken back meanwhile is found stale.
        let reused = index.numbers_reused();
        let size = self.affinity.block_size_under(spec, model);
        let size = size.unwrap_or_else(|| spec.block_size()).max(1);
        let end = spec.max_block_hashes().saturating_mul(size as usize);
        let hashes = &tokens[..tokens.len().min(end)];
        let hashes = request_content_hashes_with_seed(hashes, size as usize, seeds.event);
        let hashes: Vec<u64> = hashes.into_iter().map(|hash| hash.0).collect();
        let mut draw = Draw::new(fresh_seed());
        let mut deepest = |within: &Numbers, cap: usize| {
            let mut kept = Vec::with_capacity(cap);
            let mut below = |under: u32| draw.below(under as usize) as u32;
            index.deepest_into(&hashes, size, &within.0, cap, &mut below, &mut kept);
            // They come in no order, and equally deep holders share the reads.
            for last in (1..kept.len()).rev() {
                kept.swap(last, draw.below(last + 1));
            }
            kept.sort_by_key(|&(_, depth)| Reverse(depth));
            kept
        };

        let mut others = Numbers([u64::MAX; 16]);
        let mut held = 0;
        if let Some(number) = index.worker_number(reader.url()) {
            others.leave_out(number);
            let share = deepest(&Numbers::only(number), 1);
            held = share.first().map_or(0, |&(_, depth)| depth);
        }
        let past = |depth: u32| depth.saturating_sub(held).saturating_mul(size);
        if past(hashes.len() as u32) < least {
            return None;
        }

        let readable = |number: u32| {
            let address = index.worker_address(number)?;
            if *address == *reader.url() {
                return None;
            }
            let holder = worker_at(&address)?;
            let holds = matches!(
                holder.status(),
                WorkerStatus::Ready | WorkerStatus::Draining
            );
            let labels = &holder.metadata().spec.labels;
            let reached = domain.is_none_or(|(key, value)| labels.get(key) == Some(value));
            let peer = holder.metadata().peer_prefix.as_ref()?;
            (holds && reached && peer.identity == own.identity).then(|| Arc::clone(&peer.endpoint))
        };
        for _ in 0..LOOKUPS {
            let kept = deepest(&others, KEPT);
            for &(number, depth) in &kept {
                let tokens = past(depth);
                if tokens < least {
                    return None;
                }
                if let Some(endpoint) = readable(number) {
                    let stands = index.numbers_reused() == reused;
                    return stands.then(|| PeerSource::new(endpoint, tokens));
                }
                others.leave_out(number);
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
