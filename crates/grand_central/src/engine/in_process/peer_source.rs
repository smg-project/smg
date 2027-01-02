//! The peer a worker reads a cached prefix from, looked up as a request is sent to that worker.

use std::{cell::Cell, cmp::Reverse, mem, sync::Arc};

use kv_index::salt::content_hash_with_seed;
use smg_worker::identity::basic::Worker;

use super::{
    overlap::{set, unset, NUMBERS},
    peer_groups::{is_up, key_of, locality_value},
    InProcess,
};
use crate::{engine::HashSeeds, Draw};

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

fn hash_str(mut h: u64, text: &str) -> u64 {
    for &b in text.as_bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

type Chosen = (Reverse<u32>, bool, u16, usize, u64, Arc<str>);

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
        let kept_loads = self.loads.newest_if(reads.enabled);
        let snap = kept_loads
            .as_ref()
            .and_then(|g| g.as_deref())
            .and_then(|k| k.snapshot_for(spec.generation(), None));
        let idle = (reads.when_prefill_queued || reads.idle_min_tokens.is_some())
            && snap
                .and_then(|l| l.scored_row_for(reader))
                .is_some_and(|r| {
                    let s = &r.summary;
                    s.queue_complete
                        && s.running == 0
                        && s.queued == 0
                        && s.waiting_uncached_tokens == 0
                });
        if idle && reads.when_prefill_queued {
            return None;
        }
        let least = if idle {
            reads
                .idle_min_tokens
                .unwrap_or(reads.min_tokens)
                .max(reads.min_tokens)
        } else {
            reads.min_tokens
        };
        if tokens.len() < least as usize {
            return None;
        }
        let mut group = key_of(reads, reader, None)?;
        let index = self.affinity.index(registered)?;
        // Read ahead of the numbers, so one that is taken back meanwhile is found stale.
        let reused = index.numbers_reused();
        let rows = index.peers()?.read();
        let own = index.worker_number(reader.url());
        // One that joined under other `shadow`s or labels may be on either side by now.
        if let Some(sets) = spec.copied_sets() {
            group.side = Some(rows.side(own?, reader).filter(|side| side.0 == sets)?);
        }
        let mut peers = SmallU64::<STACK_WORDS>::from_slice(rows.numbers(&group)?);
        if let Some(number) = own {
            unset(peers.as_mut_slice(), number as usize);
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
        let reader_seed = hash_str(0xcbf2_9ce4_8422_2325, reader.url());
        let mut draw = Draw::new(reader_seed);
        let mut kept = KeptBuf(KEPT.try_with(Cell::take).unwrap_or_default());
        let mut query = |within: &[u64], cap: usize, out: &mut Vec<(u32, u32)>| {
            out.clear();
            let mut below = |under: u32| draw.below(under as usize) as u32;
            index.deepest_into(hashes.as_slice(), size, within, cap, &mut below, out);
        };

        let mut held = 0;
        if let Some(number) = own {
            let alone = SmallU64::<STACK_WORDS>::single_bit(number as usize);
            query(alone.as_slice(), 1, &mut kept.0);
            held = kept.0.first().map_or(0, |&(_, depth)| depth);
        }
        let past = |depth: u32| depth.saturating_sub(held).saturating_mul(size);
        if past(hashes.as_slice().len() as u32) < least {
            return None;
        }

        let loc_key = reads.locality_label.as_deref();
        let reader_loc = locality_value(loc_key, reader);
        let local_bits = reader_loc.and_then(|v| rows.locality_numbers(loc_key, v));
        let mut best: Option<Chosen> = None;
        let mut probe = |within: &[u64], cands: &mut Vec<(u32, u32)>, best: &mut Option<Chosen>| {
            query(within, TRIES, cands);
            let full = cands.len() == TRIES;
            cands.sort_unstable_by_key(|a| Reverse(a.1));
            let mut saturated = 0usize;
            for &(number, depth) in cands.iter() {
                if past(depth) < least || best.as_ref().is_some_and(|b| depth < b.0 .0) {
                    break;
                }
                let Some(holder) = rows
                    .address(number)
                    .filter(|&a| a != reader.url())
                    .and_then(&worker_at)
                else {
                    continue;
                };
                let stays = is_up(&*holder)
                    && key_of(reads, &*holder, rows.side(number, &*holder)) == Some(group);
                let Some(peer) = holder.metadata().peer_prefix.as_ref().filter(|_| stays) else {
                    continue;
                };
                let row = snap.and_then(|l| l.scored_row_for(&*holder));
                if row.is_some_and(|r| r.summary.active_kv_permille >= reads.max_source_kv_permille)
                {
                    saturated += 1;
                    continue;
                }
                let kv = row.map_or(u16::MAX, |r| r.summary.active_kv_permille);
                let load = row
                    .map_or(0, |r| {
                        (r.summary.running as usize).saturating_add(r.summary.queued as usize)
                    })
                    .max(holder.load());
                let same = reader_loc.is_some_and(|w| locality_value(loc_key, &*holder) == Some(w));
                let cand = (
                    Reverse(depth),
                    !same,
                    kv,
                    load,
                    hash_str(reader_seed, holder.url()),
                    Arc::clone(&peer.endpoint),
                );
                if best.as_ref().is_none_or(|b| cand < *b) {
                    *best = Some(cand);
                }
            }
            (full, saturated)
        };

        let (mut full, saturated) = probe(peers.as_slice(), &mut kept.0, &mut best);
        if best.is_none()
            && saturated > 0
            && full
            && kept.0.last().is_some_and(|&(_, d)| past(d) >= least)
        {
            kept.0
                .iter()
                .for_each(|&(n, _)| unset(peers.as_mut_slice(), n as usize));
            if peers.as_slice().iter().any(|&w| w != 0) {
                full = probe(peers.as_slice(), &mut kept.0, &mut best).0;
            }
        }
        if let Some(local) = local_bits
            .filter(|l| full && peers.as_slice().iter().zip(*l).any(|(&p, &m)| p & m != 0))
        {
            let local_peers = peers.and_slice(local);
            probe(local_peers.as_slice(), &mut kept.0, &mut best);
        }

        let (Reverse(depth), .., endpoint) = best?;
        (index.numbers_reused() == reused).then(|| PeerSource::new(endpoint, past(depth)))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_source/tests.rs"]
mod tests;
