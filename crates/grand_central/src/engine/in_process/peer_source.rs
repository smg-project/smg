//! The peer a worker reads a cached prefix from, looked up as a request is sent to that worker.

use std::{cell::Cell, mem, sync::Arc};

use kv_index::salt::content_hash_with_seed;
use smg_worker::identity::basic::Worker;

use super::{
    overlap::{is_set, set, unset, NUMBERS},
    peer_groups::{is_up, key_of, locality_value},
    InProcess,
};
use crate::{
    engine::{fingerprint, HashSeeds},
    Draw,
};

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

/// How many stale or changed winners a request retries past before giving up. The groups are told
/// of a change behind it, so a drawn holder may have gone down or moved since.
const TRIES: usize = 4;

const STACK_WORDS: usize = 16;

const STACK_HASHES: usize = 64;

struct SmallU64<const N: usize> {
    stack: [u64; N],
    heap: Vec<u64>,
    len: usize,
}

impl<const N: usize> SmallU64<N> {
    fn from_slice(src: &[u64]) -> Self {
        if src.len() <= N {
            let mut stack = [0; N];
            stack[..src.len()].copy_from_slice(src);
            Self {
                stack,
                heap: Vec::new(),
                len: src.len(),
            }
        } else {
            Self {
                stack: [0; N],
                heap: src.to_vec(),
                len: src.len(),
            }
        }
    }

    fn from_iter(iter: impl ExactSizeIterator<Item = u64>) -> Self {
        let len = iter.len();
        if len <= N {
            let mut stack = [0; N];
            for (slot, value) in stack.iter_mut().zip(iter) {
                *slot = value;
            }
            Self {
                stack,
                heap: Vec::new(),
                len,
            }
        } else {
            Self {
                stack: [0; N],
                heap: iter.collect(),
                len,
            }
        }
    }

    fn single_bit(at: usize) -> Self {
        let len = at / 64 + 1;
        let mut out = if len <= N {
            Self {
                stack: [0; N],
                heap: Vec::new(),
                len,
            }
        } else {
            Self {
                stack: [0; N],
                heap: vec![0; len],
                len,
            }
        };
        set(out.as_mut_slice(), at);
        out
    }

    fn and_slice(&self, mask: &[u64]) -> Self {
        let src = self.as_slice();
        let len = src.len().min(mask.len());
        Self::from_iter(src[..len].iter().zip(mask).map(|(&a, &b)| a & b))
    }

    fn and_not_slice(&mut self, excl: &[u64]) {
        for (word, &drop) in self.as_mut_slice().iter_mut().zip(excl) {
            *word &= !drop;
        }
    }

    fn as_slice(&self) -> &[u64] {
        if self.heap.is_empty() {
            &self.stack[..self.len]
        } else {
            &self.heap
        }
    }

    fn as_mut_slice(&mut self) -> &mut [u64] {
        if self.heap.is_empty() {
            &mut self.stack[..self.len]
        } else {
            &mut self.heap
        }
    }
}

fn intersects(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).any(|(&x, &y)| x & y != 0)
}

thread_local! {
    static KEPT: Cell<Vec<(u32, u32)>> = const { Cell::new(Vec::new()) };
}

struct KeptBuf(Vec<(u32, u32)>);

impl Drop for KeptBuf {
    fn drop(&mut self) {
        let mut kept = mem::take(&mut self.0);
        kept.clear();
        let _ = KEPT.try_with(|cell| cell.set(kept));
    }
}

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
        if !reads.enabled {
            return None;
        }
        let kept_loads = self.loads.newest_if(true);
        let snap = kept_loads
            .as_ref()
            .and_then(|g| g.as_deref())
            .and_then(|k| k.snapshot_for(spec.generation(), None));
        let idle = (reads.skip_when_idle || reads.idle_min_tokens.is_some())
            && snap
                .and_then(|l| l.scored_row_for(reader))
                .is_some_and(|r| {
                    let s = &r.summary;
                    s.queue_complete
                        && s.running == 0
                        && s.queued == 0
                        && s.waiting_uncached_tokens == 0
                });
        if idle && reads.skip_when_idle {
            return None;
        }
        let least = idle
            .then_some(reads.idle_min_tokens)
            .flatten()
            .map_or(reads.min_tokens, |t| t.max(reads.min_tokens));
        if tokens.len() < least as usize {
            return None;
        }
        let mut group = key_of(reads, reader, None)?;
        let index = self.affinity.index(registered)?;
        // Read ahead of the numbers, so one that is taken back meanwhile is found stale.
        let reused = index.numbers_reused();
        let peer_groups = index.peers()?;
        let rows = peer_groups.read();
        let own = index.worker_number(reader.url());
        // One that joined under other `shadow`s or labels may be on either side by now.
        if let Some(sets) = spec.copied_sets() {
            group.side = Some(rows.side(own?, reader).filter(|side| side.0 == sets)?);
        }
        let mut peers = SmallU64::<STACK_WORDS>::from_slice(rows.numbers(&group)?);
        if let Some(number) = own {
            unset(peers.as_mut_slice(), number as usize);
        }
        let bands = snap.map(|s| peer_groups.masks_for(&rows, s, reads.max_source_kv_permille));
        if let Some(b) = bands.as_deref() {
            peers.and_not_slice(&b.saturated);
        }
        let numbered = own.is_none_or(|number| (number as usize) < NUMBERS);
        if !numbered || peers.as_slice().iter().all(|&word| word == 0) || !index.holds_a_block() {
            return None;
        }

        let size = self.affinity.block_size_under(spec, registered);
        let size = size.unwrap_or_else(|| spec.block_size()).max(1);
        let end = spec.max_block_hashes().saturating_mul(size as usize);
        let hashes = &tokens[..tokens.len().min(end)];
        let hashes = SmallU64::<STACK_HASHES>::from_iter(
            hashes
                .chunks_exact(size as usize)
                .map(|block| content_hash_with_seed(block, seeds.event).0),
        );
        let reader_seed = fingerprint(reader.url().as_bytes());
        let mut kept = KeptBuf(KEPT.try_with(Cell::take).unwrap_or_default());
        let mut deepest = |within: &[u64], salt: u64| {
            kept.0.clear();
            let mut draw = Draw::new(reader_seed ^ salt);
            let mut below = |under: u32| draw.below(under as usize) as u32;
            index.deepest_into(hashes.as_slice(), size, within, 1, &mut below, &mut kept.0);
            kept.0.first().copied()
        };

        let mut held = 0;
        if let Some(number) = own {
            let alone = SmallU64::<STACK_WORDS>::single_bit(number as usize);
            held = deepest(alone.as_slice(), 0).map_or(0, |(_, depth)| depth);
        }
        let past = |depth: u32| depth.saturating_sub(held).saturating_mul(size);
        if past(hashes.as_slice().len() as u32) < least {
            return None;
        }

        let loc_key = reads.locality_label.as_deref();
        let reader_loc = locality_value(loc_key, reader);
        let local_bits = reader_loc.and_then(|v| rows.locality_numbers(loc_key, v));
        let readable = |number: u32| {
            let address = rows.address(number).filter(|&at| at != reader.url())?;
            let holder = worker_at(address)?;
            let side = rows.side(number, &*holder);
            let stays = is_up(&*holder) && key_of(reads, &*holder, side) == Some(group);
            let peer = holder.metadata().peer_prefix.as_ref().filter(|_| stays)?;
            let sat = snap
                .and_then(|l| l.scored_row_for(&*holder))
                .is_some_and(|r| r.summary.active_kv_permille >= reads.max_source_kv_permille);
            (!sat).then(|| Arc::clone(&peer.endpoint))
        };

        // Narrow by depth, then locality, then cooler KV/queue tier; draw within the winning set.
        for _ in 0..TRIES {
            let (mut number, depth) = deepest(peers.as_slice(), 0)?;
            let tokens = past(depth);
            if tokens < least {
                return None;
            }
            let local_scope = local_bits
                .filter(|l| intersects(peers.as_slice(), l))
                .and_then(|l| {
                    let local = peers.and_slice(l);
                    if is_set(l, number as usize) {
                        return Some(local);
                    }
                    let (n, d) = deepest(local.as_slice(), 0x9e37_79b9_7f4a_7c15)?;
                    (d == depth).then(|| {
                        number = n;
                        local
                    })
                });
            let scope = local_scope.as_ref().unwrap_or(&peers);
            if let Some(b) = bands.as_deref() {
                for (t, tier) in b.tiers[..b.tier_of(number)].iter().enumerate() {
                    if !intersects(scope.as_slice(), tier) {
                        continue;
                    }
                    let salt = (t as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let narrowed = scope.and_slice(tier);
                    if let Some((n, _)) =
                        deepest(narrowed.as_slice(), salt).filter(|&(_, d)| d == depth)
                    {
                        number = n;
                        break;
                    }
                }
            }
            if let Some(endpoint) = readable(number) {
                return (index.numbers_reused() == reused)
                    .then(|| PeerSource::new(endpoint, tokens));
            }
            unset(peers.as_mut_slice(), number as usize);
        }
        None
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_source/tests.rs"]
mod tests;
