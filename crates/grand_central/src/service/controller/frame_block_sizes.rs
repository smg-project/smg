use std::{mem, sync::Arc};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tracing::warn;

use super::wire::Checked;
use crate::worker_host::{BlockSizesSnapshot, KvTables};

pub(super) const MAX_MODELS: usize = 256;
pub(super) const MAX_STATED_PER_MODEL: usize = 16;

#[derive(Default)]
struct Said {
    map: FxHashMap<Box<str>, (u32, Vec<u32>, bool)>,
    capped: bool,
    pruned: u32,
}

#[derive(Default)]
pub(super) struct SharedSaid(Mutex<Said>);

impl SharedSaid {
    fn prune(said: &mut Said, snap: &BlockSizesSnapshot) {
        said.map.retain(|m, (r, ..)| snap.1.get(m) == Some(r));
        said.capped &= said.map.len() >= MAX_MODELS;
        said.pruned = snap.0;
    }

    #[cold]
    fn refresh(&self, snapshot: &mut Arc<BlockSizesSnapshot>, tables: &KvTables) {
        *snapshot = tables.block_sizes_snapshot();
        Self::prune(&mut self.0.lock(), &tables.block_sizes_snapshot());
    }

    #[cold]
    fn warn_mismatch(&self, model: &str, stated: u32, tables: &KvTables) {
        let mut said = self.0.lock();
        let snap = tables.block_sizes_snapshot();
        let rec = match snap.1.get(model) {
            Some(&r) if r != 0 && r != stated => r,
            Some(_) => return,
            None => return Self::prune(&mut said, &snap),
        };
        let cap = if let Some((kept, seen, capped)) = said.map.get_mut(model) {
            if *kept != rec {
                (*kept, *capped) = (rec, false);
                seen.clear();
            }
            if *capped || seen.contains(&stated) {
                return;
            }
            *capped = seen.len() >= MAX_STATED_PER_MODEL;
            if !*capped {
                seen.push(stated);
            }
            capped.then_some(MAX_STATED_PER_MODEL)
        } else {
            if said.map.len() >= MAX_MODELS && said.pruned != snap.0 {
                Self::prune(&mut said, &snap);
            }
            if said.map.len() < MAX_MODELS {
                said.map.insert(model.into(), (rec, vec![stated], false));
                None
            } else if !mem::replace(&mut said.capped, true) {
                Some(MAX_MODELS)
            } else {
                return;
            }
        };
        drop(said);
        if let Some(cap) = cap {
            warn!(%model, recorded_block_size = rec, cap, "mismatched frame block sizes reached the controller's tracking bound: further mismatches are suppressed until a model's block size of record leaves or moves");
        } else {
            warn!(%model, frame_block_size = stated, recorded_block_size = rec, "a Decide frame's `block_size` is not this model's block size of record: its blocks match no block that a worker stores by another size");
        }
    }
}

pub(super) struct FrameBlockSizes(Option<(Arc<KvTables>, Arc<BlockSizesSnapshot>)>);

impl FrameBlockSizes {
    pub(super) fn of(tables: Option<Arc<KvTables>>) -> Self {
        Self(tables.map(|t| (Arc::clone(&t), t.block_sizes_snapshot())))
    }

    #[inline(always)]
    pub(super) fn check(&mut self, request: &Checked, shared: &SharedSaid) {
        let (model, stated) = (request.model(), request.token_block_size());
        if let Some((tables, snap)) = self.0.as_mut().filter(|_| stated != 0) {
            if tables.block_sizes_epoch() != snap.0 {
                shared.refresh(snap, tables);
            }
            if snap.1.get(model).is_some_and(|&r| r != 0 && r != stated) {
                shared.warn_mismatch(model, stated, tables);
            }
        }
    }
}
