//! Engine load gauges mirrored from the scored load snapshot.

use std::sync::Arc;

use rustc_hash::FxHashMap;

use crate::{
    identity::basic::Worker,
    metrics::{
        intern_model_label, series,
        writers::{engine_pd_mask, intern_string, registered_engine_role, Metrics},
    },
    registry::{worker_model_ids, Generation, WorkerRegistry},
    worker::WorkerLoadResponse,
};

pub(super) type GaugeUpdate = (Arc<str>, Option<(Arc<dyn Worker>, Arc<WorkerLoadResponse>)>);

struct WrittenGauges {
    models: Vec<Arc<str>>,
    role: &'static str,
    generation: u64,
    /// `dp_rank -> (seen_generation, capacity_generation)`.
    ranks: FxHashMap<i32, (u64, u64)>,
    /// `(dp_rank, interned disagg_mode) -> (prev_mask, curr_mask)`.
    pd: FxHashMap<(i32, Arc<str>), (u8, u8)>,
}

/// Mirrors `smg_engine_*` gauges to the scored entries of `LoadSnapshot`.
/// Serialized with snapshot mutations outside the watch writer lock so gauge
/// state follows scoring without stalling snapshot readers.
#[derive(Default)]
pub(super) struct EngineGauges {
    written: FxHashMap<Arc<str>, WrittenGauges>,
    models_scratch: Vec<Arc<str>>,
}

impl EngineGauges {
    pub(super) fn sync<G: Generation>(
        &mut self,
        registry: &WorkerRegistry<G>,
        updates: Vec<GaugeUpdate>,
    ) {
        for (url, next) in updates {
            match next {
                Some((worker, load)) if load.current_ranks().next().is_some() => {
                    self.write_and_diff(url, &worker, &load);
                }
                _ => self.clear_url(registry, &url),
            }
        }
    }

    pub(super) fn clear_url<G: Generation>(&mut self, registry: &WorkerRegistry<G>, url: &str) {
        if let Some((url, prev)) = self.written.remove_entry(url) {
            let live = live_worker(registry, &url);
            if live.is_some() || series::installed().is_none() {
                clear_written(&url, &prev);
            }
        }
    }

    pub(super) fn clear_all<G: Generation>(&mut self, registry: &WorkerRegistry<G>) {
        let plain_recorder = series::installed().is_none();
        for (url, prev) in self.written.drain() {
            let live = live_worker(registry, &url);
            if live.is_some() || plain_recorder {
                clear_written(&url, &prev);
            }
        }
    }

    fn write_and_diff(
        &mut self,
        url: Arc<str>,
        worker: &Arc<dyn Worker>,
        load: &WorkerLoadResponse,
    ) {
        let role = registered_engine_role(*worker.worker_type());
        let primary = worker.model_id();
        let single_label;
        let next_models: &[Arc<str>] = if worker.any_model(&mut |card| card.id != primary) {
            self.models_scratch.clear();
            for model in worker_model_ids(worker) {
                Metrics::record_engine_load(worker.as_ref(), &model, role, load);
                let label = intern_model_label(&model);
                if !contains_label(&self.models_scratch, &label) {
                    self.models_scratch.push(label);
                }
            }
            &self.models_scratch
        } else {
            Metrics::record_engine_load(worker.as_ref(), primary, role, load);
            single_label = intern_model_label(primary);
            std::slice::from_ref(&single_label)
        };

        let entry = self
            .written
            .entry(Arc::clone(&url))
            .or_insert_with(|| WrittenGauges {
                models: Vec::new(),
                role,
                generation: 0,
                ranks: FxHashMap::default(),
                pd: FxHashMap::default(),
            });

        let prev_gen = entry.generation;
        let role_changed = prev_gen > 0 && entry.role != role;
        if role_changed {
            for old_model in &entry.models {
                clear_model_ranks(&url, old_model, entry.role, &entry.ranks, prev_gen);
            }
            entry.ranks.clear();
            entry.role = role;
        } else if prev_gen > 0 {
            for old_model in &entry.models {
                if !contains_label(next_models, old_model) {
                    clear_model_ranks(&url, old_model, entry.role, &entry.ranks, prev_gen);
                }
            }
        }

        entry.generation += 1;
        let next_gen = entry.generation;
        for row in load.current_ranks() {
            let (seen, cap) = entry.ranks.entry(row.dp_rank).or_insert((0, 0));
            *seen = next_gen;
            if row.max_total_num_tokens > 0 {
                *cap = next_gen;
            }
            if let Some(pd_role) = row.disagg_mode.as_deref() {
                let mask = engine_pd_mask(row);
                if mask != 0 {
                    entry
                        .pd
                        .entry((row.dp_rank, intern_string(pd_role)))
                        .or_insert((0, 0))
                        .1 |= mask;
                }
            }
        }

        if prev_gen > 0 && !role_changed {
            entry.ranks.retain(|&rank, &mut (seen, cap)| {
                let rank_gone = seen != next_gen;
                let cap_gone = cap == prev_gen;
                if rank_gone || cap_gone {
                    for old_model in &entry.models {
                        if contains_label(next_models, old_model) {
                            Metrics::clear_engine_rank_gauges(
                                &url, old_model, rank, role, rank_gone, cap_gone,
                            );
                        }
                    }
                }
                !rank_gone
            });
        }
        if !same_labels(&entry.models, next_models) {
            entry.models.clear();
            entry.models.extend_from_slice(next_models);
        }

        if !entry.pd.is_empty() {
            entry.pd.retain(|(rank, pd_role), (prev_mask, curr_mask)| {
                let dropped = *prev_mask & !*curr_mask;
                if dropped != 0 {
                    Metrics::clear_engine_pd_gauges(&url, pd_role, *rank, dropped);
                }
                *prev_mask = *curr_mask;
                *curr_mask = 0;
                *prev_mask != 0
            });
        }
    }
}

fn live_worker<G: Generation>(registry: &WorkerRegistry<G>, url: &str) -> Option<Arc<dyn Worker>> {
    registry.get_by_url(url).filter(|w| w.url() == url)
}

fn clear_written(url: &Arc<str>, written: &WrittenGauges) {
    for model in &written.models {
        clear_model_ranks(url, model, written.role, &written.ranks, written.generation);
    }
    for ((rank, pd_role), &(mask, _)) in &written.pd {
        Metrics::clear_engine_pd_gauges(url, pd_role, *rank, mask);
    }
}

fn clear_model_ranks(
    url: &Arc<str>,
    model: &Arc<str>,
    role: &'static str,
    ranks: &FxHashMap<i32, (u64, u64)>,
    live_gen: u64,
) {
    for (&rank, &(_, cap)) in ranks {
        Metrics::clear_engine_rank_gauges(url, model, rank, role, true, cap == live_gen);
    }
}

fn same_label(a: &Arc<str>, b: &Arc<str>) -> bool {
    Arc::ptr_eq(a, b) || **a == **b
}

fn contains_label(labels: &[Arc<str>], target: &Arc<str>) -> bool {
    labels.iter().any(|label| same_label(label, target))
}

fn same_labels(a: &[Arc<str>], b: &[Arc<str>]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same_label(x, y))
}
