use std::{mem, sync::Arc};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tracing::warn;

use crate::worker_host::KvTables;

pub(super) const MAX_MODELS: usize = 256;
pub(super) const MAX_STATED_PER_MODEL: usize = 16;

#[derive(Clone, Copy)]
enum Handed {
    None,
    Pair(u64),
    ModelCapped(u64),
    Rejected(u64),
}

#[derive(Default)]
struct Said {
    map: FxHashMap<Arc<str>, (u64, Vec<u32>, bool)>,
    capped: bool,
    pruned: u32,
}

impl Said {
    fn seen(&self, model: &str, stated: u32, rev: u64) -> bool {
        self.map
            .get(model)
            .is_some_and(|(k, s, c)| *k == rev && (*c || s.contains(&stated)))
    }

    fn mark(&mut self, key: Arc<str>, stated: u32, handed: Handed) {
        let (rev, suppress_model) = match handed {
            Handed::Pair(rev) => (rev, false),
            Handed::ModelCapped(rev) => (rev, true),
            Handed::None | Handed::Rejected(_) => return,
        };
        if let Some((k, s, c)) = self.map.get_mut(&*key) {
            if *k != rev {
                (*k, *c) = (rev, false);
                s.clear();
            }
            *c |= suppress_model;
            if !*c && !s.contains(&stated) && s.len() < MAX_STATED_PER_MODEL {
                s.push(stated);
            }
        } else if self.map.len() < MAX_MODELS {
            let seen = if suppress_model { vec![] } else { vec![stated] };
            self.map.insert(key, (rev, seen, suppress_model));
        }
    }
}

#[derive(Default)]
pub(super) struct SharedSaid(Mutex<Said>);

impl SharedSaid {
    #[cfg(test)]
    pub(super) fn lock_for_test(&self) -> impl Drop + '_ {
        self.0.lock()
    }

    #[cfg(test)]
    pub(super) fn warn_mismatch_for_test(
        &self,
        model: &str,
        stated: u32,
        tables: &KvTables,
        before_prune: impl FnOnce(),
    ) {
        let _ = self.warn_mismatch_with(model, stated, tables, before_prune);
    }

    fn prune(said: &mut Said, tables: &KvTables) {
        // Read live shard records under `SharedSaid`'s lock so prunes only move forward and never
        // drop a newer generation recorded by another decider.
        let epoch = tables.block_sizes_epoch();
        said.map.retain(|m, (rev, ..)| {
            tables
                .block_size_entry(m)
                .is_some_and(|(_, _, r)| r == *rev)
        });
        said.capped &= said.map.len() >= MAX_MODELS;
        said.pruned = epoch;
    }

    #[cold]
    fn warn_mismatch(&self, model: &str, stated: u32, tables: &KvTables) -> Handed {
        self.warn_mismatch_with(model, stated, tables, || {})
    }

    fn warn_mismatch_with(
        &self,
        model: &str,
        stated: u32,
        tables: &KvTables,
        before_prune: impl FnOnce(),
    ) -> Handed {
        let mut said = self.0.lock();
        if !said.map.contains_key(model)
            && said.map.len() >= MAX_MODELS
            && said.pruned != tables.block_sizes_epoch()
        {
            before_prune();
            Self::prune(&mut said, tables);
        }
        // Read live shard entries under the lock and after any prune so a concurrent removal
        // before the prune cannot insert a stale revision into a freed slot.
        let Some((key, rec, rev)) = tables.block_size_entry(model) else {
            said.map.remove(model);
            said.capped &= said.map.len() >= MAX_MODELS;
            return Handed::None;
        };
        if rec == 0 || stated == rec {
            return Handed::None;
        }
        let (handed, cap) = if let Some((kept, seen, capped)) = said.map.get_mut(model) {
            if *kept != rev {
                (*kept, *capped) = (rev, false);
                seen.clear();
            }
            if *capped {
                return Handed::ModelCapped(rev);
            }
            if seen.contains(&stated) {
                return Handed::Pair(rev);
            }
            *capped = seen.len() >= MAX_STATED_PER_MODEL;
            if *capped {
                (Handed::ModelCapped(rev), Some(MAX_STATED_PER_MODEL))
            } else {
                seen.push(stated);
                (Handed::Pair(rev), None)
            }
        } else if said.map.len() < MAX_MODELS {
            said.map.insert(key, (rev, vec![stated], false));
            (Handed::Pair(rev), None)
        } else if !mem::replace(&mut said.capped, true) {
            (Handed::Rejected(rev), Some(MAX_MODELS))
        } else {
            return Handed::Rejected(rev);
        };
        drop(said);
        if let Some(cap) = cap {
            warn!(%model, recorded_block_size = rec, cap, "mismatched frame block sizes reached the controller's tracking bound: further mismatches are suppressed until a model's block size of record leaves or moves");
        } else {
            warn!(%model, frame_block_size = stated, recorded_block_size = rec, "a Decide frame's `block_size` is not this model's block size of record: its blocks match no block that a worker stores by another size (a gateway of this build hashes by the spec's `view.block_size`, or by 16 tokens)");
        }
        handed
    }
}

struct Local {
    tables: Arc<KvTables>,
    epoch: u32,
    known: FxHashMap<Arc<str>, (u32, u64)>,
    handed: Said,
    rejected: FxHashMap<Arc<str>, u64>,
}

impl Local {
    fn seen(&self, model: &str, stated: u32, rev: u64) -> bool {
        self.handed.seen(model, stated, rev) || self.rejected.get(model) == Some(&rev)
    }

    #[cold]
    fn refresh(&mut self, epoch: u32) {
        self.epoch = epoch;
        self.known.clear();
        self.handed = Said::default();
        self.rejected.clear();
    }

    #[cold]
    fn report(&mut self, model: &str, stated: u32, key: Option<Arc<str>>, shared: &SharedSaid) {
        let handed = shared.warn_mismatch(model, stated, &self.tables);
        let key = || {
            key.unwrap_or_else(|| {
                self.known
                    .get_key_value(model)
                    .map_or_else(|| Arc::from(model), |(k, _)| Arc::clone(k))
            })
        };
        match handed {
            Handed::None => {}
            Handed::Rejected(rev) => {
                if self.rejected.len() < MAX_MODELS {
                    self.rejected.insert(key(), rev);
                }
            }
            other => self.handed.mark(key(), stated, other),
        }
    }

    #[cold]
    fn miss(&mut self, model: &str, stated: u32, shared: &SharedSaid) {
        let Some((key, rec, rev)) = self.tables.block_size_entry(model) else {
            return;
        };
        if self.known.len() < MAX_MODELS {
            self.known.insert(Arc::clone(&key), (rec, rev));
        }
        if rec != 0 && stated != rec && !self.seen(model, stated, rev) {
            self.report(model, stated, Some(key), shared);
        }
    }
}

pub(super) struct FrameBlockSizes(Option<Local>);

impl FrameBlockSizes {
    pub(super) fn of(tables: Option<Arc<KvTables>>) -> Self {
        Self(tables.map(|tables| Local {
            epoch: tables.block_sizes_epoch(),
            tables,
            known: FxHashMap::default(),
            handed: Said::default(),
            rejected: FxHashMap::default(),
        }))
    }

    #[inline(always)]
    pub(super) fn check(&mut self, model: &str, stated: u32, shared: &SharedSaid) {
        let Some(local) = self.0.as_mut().filter(|_| stated != 0) else {
            return;
        };
        if !local.tables.has_block_sizes() {
            return;
        }
        let epoch = local.tables.block_sizes_epoch();
        if epoch != local.epoch {
            local.refresh(epoch);
        }
        if let Some(&(rec, rev)) = local.known.get(model) {
            if rec != 0 && stated != rec && !local.seen(model, stated, rev) {
                local.report(model, stated, None, shared);
            }
            return;
        }
        local.miss(model, stated, shared);
    }
}
