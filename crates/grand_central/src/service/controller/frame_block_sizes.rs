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
    ModelsCapped,
}

#[derive(Default)]
struct Said {
    map: FxHashMap<Arc<str>, (u64, Vec<u32>, bool)>,
    capped: bool,
    pruned: u32,
}

impl Said {
    fn seen(&self, model: &str, stated: u32, rev: u64) -> bool {
        self.map.get(model).map_or(self.capped, |(k, s, c)| {
            *k == rev && (*c || s.contains(&stated))
        })
    }

    fn mark(&mut self, key: Arc<str>, stated: u32, handed: Handed) {
        let (rev, cap_model) = match handed {
            Handed::None => return,
            Handed::ModelsCapped => {
                self.capped = true;
                return;
            }
            Handed::Pair(rev) => (rev, false),
            Handed::ModelCapped(rev) => (rev, true),
        };
        if let Some((k, s, c)) = self.map.get_mut(&*key) {
            if *k != rev {
                (*k, *c) = (rev, false);
                s.clear();
            }
            *c |= cap_model;
            if !*c && !s.contains(&stated) && s.len() < MAX_STATED_PER_MODEL {
                s.push(stated);
            }
        } else if self.map.len() < MAX_MODELS {
            let seen = if cap_model { Vec::new() } else { vec![stated] };
            self.map.insert(key, (rev, seen, cap_model));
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
        let mut said = self.0.lock();
        // Read live shard entries under the lock so stale pre-lock generations cannot overwrite
        // newer suppression state.
        let Some((key, rec, rev)) = tables.block_size_entry(model) else {
            Self::prune(&mut said, tables);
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
        } else {
            if said.map.len() >= MAX_MODELS && said.pruned != tables.block_sizes_epoch() {
                Self::prune(&mut said, tables);
            }
            if said.map.len() < MAX_MODELS {
                said.map.insert(key, (rev, vec![stated], false));
                (Handed::Pair(rev), None)
            } else if !mem::replace(&mut said.capped, true) {
                (Handed::ModelsCapped, Some(MAX_MODELS))
            } else {
                return Handed::ModelsCapped;
            }
        };
        drop(said);
        if let Some(cap) = cap {
            warn!(%model, recorded_block_size = rec, cap, "mismatched frame block sizes reached the controller's tracking bound: further mismatches are suppressed until a model's block size of record leaves or moves");
        } else {
            warn!(%model, frame_block_size = stated, recorded_block_size = rec, "a Decide frame's `block_size` is not this model's block size of record: its blocks match no block that a worker stores by another size (transient if a frame states the previous size before HashingPush arrives)");
        }
        handed
    }
}

struct Local {
    tables: Arc<KvTables>,
    epoch: u32,
    known: FxHashMap<Arc<str>, (u32, u64)>,
    handed: Said,
}

impl Local {
    #[cold]
    fn refresh(&mut self, epoch: u32) {
        self.epoch = epoch;
        self.known.clear();
        self.handed = Said::default();
    }

    #[cold]
    fn report(&mut self, model: &str, stated: u32, key: Option<Arc<str>>, shared: &SharedSaid) {
        let handed = shared.warn_mismatch(model, stated, &self.tables);
        if !matches!(handed, Handed::None) {
            let key = key.unwrap_or_else(|| {
                self.known
                    .get_key_value(model)
                    .map_or_else(|| Arc::from(model), |(k, _)| Arc::clone(k))
            });
            self.handed.mark(key, stated, handed);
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
        if rec != 0 && stated != rec && !self.handed.seen(model, stated, rev) {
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
            if rec != 0 && stated != rec && !local.handed.seen(model, stated, rev) {
                local.report(model, stated, None, shared);
            }
            return;
        }
        local.miss(model, stated, shared);
    }
}
