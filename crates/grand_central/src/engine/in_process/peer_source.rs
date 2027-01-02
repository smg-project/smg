//! The peer a worker reads a cached prefix from, looked up as a request is sent to that worker.

use std::{cell::Cell, mem, sync::Arc};

use kv_index::salt::content_hash_with_seed;
use smg_worker::identity::basic::Worker;

use super::{
    overlap::{set, unset, NUMBERS},
    peer_groups::{is_up, key_of},
    InProcess,
};
use crate::{document::spec::AppliedSpec, engine::HashSeeds, fresh_seed, Draw};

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

type PeerInput<'a> = Result<(&'a [u64], u32, u32), (&'a [u32], HashSeeds)>;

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
        let doc = self.in_force();
        self.peer_source_in(&doc.spec, reader, model, Err((tokens, seeds)), worker_at)
    }

    pub(crate) fn peer_source_in(
        &self,
        spec: &AppliedSpec,
        reader: &dyn Worker,
        model: &str,
        input: PeerInput<'_>,
        worker_at: impl Fn(&str) -> Option<Arc<dyn Worker>>,
    ) -> Option<PeerSource> {
        // The settings are the model's that the request names, and the index is its workers' own.
        let registered = reader.model_id();
        let named = if model == registered {
            None
        } else {
            reader.canonical_model_id(model)
        };
        let reads = spec.peer_reads_for(named.as_deref().unwrap_or(registered));
        let least = reads.min_tokens;
        if match input {
            Err((tokens, _)) => tokens.len() < least as usize,
            Ok((_, _, pt)) => pt != 0 && pt < least,
        } {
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
        let buf;
        let hashes: &[u64] = match input {
            Err((tokens, seeds)) => {
                let end = spec.max_block_hashes().saturating_mul(size as usize);
                let chunks = tokens[..tokens.len().min(end)].chunks_exact(size as usize);
                buf = SmallU64::<STACK_HASHES>::from_iter(
                    chunks.map(|b| content_hash_with_seed(b, seeds.event).0),
                );
                buf.as_slice()
            }
            Ok((blocks, bs, pt)) => {
                let stated = if bs > 0 { bs } else { spec.block_size() }.max(1);
                if stated != size || (blocks.len() == 1 && pt != 0 && pt < size) {
                    return None;
                }
                &blocks[..blocks.len().min(spec.max_block_hashes())]
            }
        };
        let mut draw = Draw::new(fresh_seed());
        let mut kept = KeptBuf(KEPT.try_with(Cell::take).unwrap_or_default());
        // Of equally deep holders the index draws one, so that they share the reads.
        let mut deepest = |within: &[u64]| {
            kept.0.clear();
            let mut below = |under: u32| draw.below(under as usize) as u32;
            index.deepest_into(hashes, size, within, 1, &mut below, &mut kept.0);
            kept.0.first().copied()
        };

        let mut held = 0;
        if let Some(number) = own {
            let alone = SmallU64::<STACK_WORDS>::single_bit(number as usize);
            held = deepest(alone.as_slice()).map_or(0, |(_, depth)| depth);
        }
        let past = |depth: u32| depth.saturating_sub(held).saturating_mul(size);
        if past(hashes.len() as u32) < least {
            return None;
        }

        let readable = |number: u32| {
            let address = rows.address(number).filter(|&at| at != reader.url())?;
            let holder = worker_at(address)?;
            let side = rows.side(number, &*holder);
            let stays = is_up(&*holder) && key_of(reads, &*holder, side) == Some(group);
            let peer = holder.metadata().peer_prefix.as_ref()?;
            stays.then(|| Arc::clone(&peer.endpoint))
        };
        for _ in 0..TRIES {
            let (number, depth) = deepest(peers.as_slice())?;
            let tokens = past(depth);
            if tokens < least {
                return None;
            }
            if let Some(endpoint) = readable(number) {
                let stands = index.numbers_reused() == reused;
                return stands.then(|| PeerSource::new(endpoint, tokens));
            }
            unset(peers.as_mut_slice(), number as usize);
        }
        None
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_source/tests.rs"]
mod tests;
