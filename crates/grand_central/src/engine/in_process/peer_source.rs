//! The peer a placed worker reads a cached prefix from, looked up after placement.

use std::{
    fmt,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use arc_swap::ArcSwapOption;
use kv_index::salt::request_content_hashes_with_seed;
use rustc_hash::FxHashMap;
use smg_worker::{identity::basic::Worker, labels::peer_prefix, worker::WorkerStatus};

use super::{
    lists::LentList,
    overlap::{listed_under, CacheIndex},
    request::PlaceRequest,
    Loaded, WorkerLists,
};
use crate::{fresh_seed, Draw};

/// Where a placed worker may read the part of a cached prefix it does not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PeerSource {
    /// The holder's peer endpoint, as the holder states it.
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

const KEPT: usize = 4;

const STANDS: Duration = Duration::from_secs(1);

type Workers = [Arc<dyn Worker>];

#[derive(Default)]
pub(super) struct PoolPeers(ArcSwapOption<Table>);

impl fmt::Debug for PoolPeers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PoolPeers")
            .field(&self.0.load().is_some())
            .finish()
    }
}

struct Table {
    model: Box<str>,
    read_at: Instant,
    decodes: Option<Weak<Workers>>,
    peers: Option<Peers>,
}

struct Peers {
    index: Arc<dyn CacheIndex>,
    reused: u64,
    block_size: u32,
    min_tokens: u32,
    depth: usize,
    rows: Vec<Peer>,
    by_address: FxHashMap<Box<str>, usize>,
    by_number: FxHashMap<u32, usize>,
    domains: Vec<Vec<u64>>,
}

struct Peer {
    endpoint: Arc<str>,
    domain: usize,
    number: Option<u32>,
    decodes: bool,
    row: usize,
}

impl Loaded<'_, '_> {
    #[inline(never)]
    pub(super) fn peer_source(
        self,
        request: &PlaceRequest<'_>,
        worker: &dyn Worker,
    ) -> Option<PeerSource> {
        let tokens = request.prompt.tokens?;
        let (readers, decodes) = match &request.lists {
            WorkerLists::Single(list) => (*list, None),
            WorkerLists::Pair(pair) => (pair.prefill, Some(pair.decode)),
            WorkerLists::Encode(lists) => (lists.pair.prefill, Some(lists.pair.decode)),
            WorkerLists::None => return None,
        };
        let kept = &self.members_of(readers).peers.0;
        let table = match kept
            .load_full()
            .filter(|t| t.stands(request.model, decodes))
        {
            Some(table) => table,
            None => {
                let table = Arc::new(self.read_peers(request.model, readers, decodes));
                kept.store(Some(Arc::clone(&table)));
                table
            }
        };
        let sides = [
            readers.workers,
            decodes.map_or(readers.workers, |d| d.workers),
        ];
        table
            .peers
            .as_ref()?
            .source(worker, tokens, request.prompt.seeds.event, sides)
    }

    fn read_peers(
        self,
        model: &str,
        readers: LentList<'_>,
        decodes: Option<LentList<'_>>,
    ) -> Table {
        Table {
            model: model.into(),
            read_at: Instant::now(),
            decodes: decodes.map(|list| Arc::downgrade(list.workers)),
            peers: self.peers_of(model, readers.workers, decodes.map(|list| &**list.workers)),
        }
    }

    fn peers_of(self, model: &str, readers: &Workers, decodes: Option<&Workers>) -> Option<Peers> {
        let spec = &self.document.spec;
        let first = readers.first()?;
        let named = listed_under(first.as_ref(), model);
        let reads = spec.peer_reads_for(named.as_deref().unwrap_or_else(|| first.model_id()))?;
        let index = self.affinity.index(first.model_id())?;
        // Read ahead of the numbers, so one that is taken back meanwhile is found stale.
        let reused = index.numbers_reused();
        let block_size = self.affinity.block_size_under(spec, first.model_id());
        let mut peers = Peers {
            reused,
            block_size: block_size.unwrap_or_else(|| spec.block_size()).max(1),
            min_tokens: reads.min_tokens,
            depth: spec.max_block_hashes(),
            rows: Vec::new(),
            by_address: FxHashMap::default(),
            by_number: FxHashMap::default(),
            domains: Vec::new(),
            index,
        };
        let mut domains = FxHashMap::default();
        let decodes = decodes.unwrap_or_default().iter().enumerate();
        let listed = readers.iter().enumerate().map(|worker| (false, worker));
        for (decodes, (row, worker)) in listed.chain(decodes.map(|worker| (true, worker))) {
            let Some(peer) = peer_prefix(worker.as_ref()) else {
                continue;
            };
            let labels = &worker.metadata().spec.labels;
            let label = match &reads.domain_label {
                Some(key) => match labels.get(key) {
                    Some(value) => value.as_str(),
                    None => continue,
                },
                None => "",
            };
            let next = domains.len();
            let domain = *domains.entry((peer.identity, label)).or_insert(next);
            peers.domains.resize_with(domains.len(), Vec::new);
            let number = peers.index.worker_number(worker.url());
            let at = peers.rows.len();
            if let Some(number) = number {
                mark(&mut peers.domains[domain], number);
                peers.by_number.insert(number, at);
            }
            peers.by_address.insert(worker.url().into(), at);
            peers.rows.push(Peer {
                endpoint: peer.endpoint.into(),
                domain,
                number,
                decodes,
                row,
            });
        }
        (peers.rows.len() > 1).then_some(peers)
    }
}

impl Table {
    fn stands(&self, model: &str, decodes: Option<LentList<'_>>) -> bool {
        let same_decodes = match (&self.decodes, decodes) {
            (None, None) => true,
            (Some(kept), Some(list)) => std::ptr::addr_eq(kept.as_ptr(), Arc::as_ptr(list.workers)),
            _ => false,
        };
        *self.model == *model
            && same_decodes
            && self.read_at.elapsed() < STANDS
            && self.peers.as_ref().is_none_or(Peers::numbers_stand)
    }
}

impl Peers {
    fn numbers_stand(&self) -> bool {
        self.index.numbers_reused() == self.reused
    }

    fn source(
        &self,
        worker: &dyn Worker,
        tokens: &[u32],
        seed: u64,
        sides: [&Arc<Workers>; 2],
    ) -> Option<PeerSource> {
        let reader = self.rows.get(*self.by_address.get(worker.url())?)?;
        let within = self.domains.get(reader.domain)?;
        let size = self.block_size as usize;
        let hashes_of = |blocks: usize| -> Vec<u64> {
            let end = tokens.len().min(blocks.saturating_mul(size));
            let hashes = request_content_hashes_with_seed(&tokens[..end], size, seed);
            hashes.into_iter().map(|hash| hash.0).collect()
        };
        let mut draw = Draw::new(fresh_seed());
        let mut deepest = |hashes: &[u64], within: &[u64]| {
            let mut kept = Vec::with_capacity(KEPT);
            let mut below = |under: u32| draw.below(under as usize) as u32;
            self.index
                .deepest_into(hashes, self.block_size, within, KEPT, &mut below, &mut kept);
            kept
        };
        // A prompt no peer holds costs one block's hash.
        if deepest(&hashes_of(1), within).is_empty() {
            return None;
        }
        let hashes = hashes_of(self.depth);
        let mut holders = deepest(&hashes, within);
        holders.retain(|(number, _)| {
            let peer = self.by_number.get(number).and_then(|&at| self.rows.get(at));
            let worker = peer.and_then(|peer| sides[usize::from(peer.decodes)].get(peer.row));
            worker.is_some_and(|worker| can_be_read(worker.as_ref()))
        });
        let most = holders.iter().map(|&(_, depth)| depth).max()?;
        holders.retain(|&(_, depth)| depth == most);
        let own = reader.number.map_or(0, |number| {
            let mut alone = Vec::new();
            mark(&mut alone, number);
            deepest(&hashes, &alone)
                .first()
                .map_or(0, |&(_, depth)| depth)
        });
        let tokens = most.saturating_sub(own).saturating_mul(self.block_size);
        drop(deepest);
        if tokens < self.min_tokens || !self.numbers_stand() {
            return None;
        }
        let (number, _) = holders.get(draw.below(holders.len()))?;
        let holder = self.rows.get(*self.by_number.get(number)?)?;
        Some(PeerSource::new(Arc::clone(&holder.endpoint), tokens))
    }
}

fn can_be_read(worker: &dyn Worker) -> bool {
    matches!(
        worker.status(),
        WorkerStatus::Ready | WorkerStatus::Draining
    )
}

fn mark(mask: &mut Vec<u64>, number: u32) {
    let word = number as usize / 64;
    if mask.len() <= word {
        mask.resize(word + 1, 0);
    }
    mask[word] |= 1 << (number % 64);
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/peer_source/tests.rs"]
mod tests;
