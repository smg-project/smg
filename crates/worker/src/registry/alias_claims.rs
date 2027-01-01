use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

use super::WorkerId;
use crate::{identity::basic::Worker, labels::shadow_set, runtime_profile::RuntimeProfile};

/// One active model alias passed to `Generation::of_fleet` when a fleet generation publishes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedModelAlias {
    pub alias: String,
    pub canonical_id: Arc<str>,
    pub self_hosted: bool,
}

#[derive(Debug)]
pub(super) struct ResolvedAlias<G> {
    pub(super) canonical_id: Arc<str>,
    pub(super) self_hosted: bool,
    pub(super) pinned: Option<Arc<G>>,
}

#[derive(Debug, Default)]
struct ClaimCounts {
    self_hosted: usize,
    external: usize,
}

#[derive(Debug)]
struct WorkerAliasClaims {
    self_hosted: bool,
    claims: Vec<(String, String)>,
}

/// Registration-time alias claims indexed by worker for teardown and by alias
/// in first-claim order for O(1) ownership checks and deterministic handoff.
#[derive(Debug, Default)]
pub(super) struct AliasClaims {
    by_worker: FxHashMap<WorkerId, WorkerAliasClaims>,
    by_alias: FxHashMap<String, Vec<(String, ClaimCounts)>>,
}

impl AliasClaims {
    fn add_claims(&mut self, self_hosted: bool, claims: &[(String, String)]) {
        for (alias, canonical_id) in claims {
            let targets = self.by_alias.entry(alias.clone()).or_default();
            if let Some((_, counts)) = targets.iter_mut().find(|(id, _)| id == canonical_id) {
                if self_hosted {
                    counts.self_hosted += 1;
                } else {
                    counts.external += 1;
                }
            } else {
                targets.push((
                    canonical_id.clone(),
                    ClaimCounts {
                        self_hosted: usize::from(self_hosted),
                        external: usize::from(!self_hosted),
                    },
                ));
            }
        }
    }

    fn release_claims(&mut self, self_hosted: bool, claims: &[(String, String)]) {
        for (alias, canonical_id) in claims {
            let Some(targets) = self.by_alias.get_mut(alias) else {
                continue;
            };
            if let Some(pos) = targets.iter().position(|(id, _)| id == canonical_id) {
                let counts = &mut targets[pos].1;
                if self_hosted {
                    counts.self_hosted = counts.self_hosted.saturating_sub(1);
                } else {
                    counts.external = counts.external.saturating_sub(1);
                }
                if counts.self_hosted == 0 && counts.external == 0 {
                    targets.remove(pos);
                }
            }
            if targets.is_empty() {
                self.by_alias.remove(alias);
            }
        }
    }

    pub(super) fn add_worker(
        &mut self,
        worker_id: WorkerId,
        self_hosted: bool,
        claims: Vec<(String, String)>,
    ) {
        let old = self.replace_worker(worker_id, self_hosted, claims);
        debug_assert!(old.is_empty());
    }

    pub(super) fn remove_worker(&mut self, worker_id: &WorkerId) -> Vec<(String, String)> {
        let Some(entry) = self.by_worker.remove(worker_id) else {
            return Vec::new();
        };
        self.release_claims(entry.self_hosted, &entry.claims);
        entry.claims
    }

    pub(super) fn replace_worker(
        &mut self,
        worker_id: WorkerId,
        self_hosted: bool,
        claims: Vec<(String, String)>,
    ) -> Vec<(String, String)> {
        // Increment new claims before decrementing old ones so retained
        // `(alias, canonical_id)` pairs keep their first-claim position.
        self.add_claims(self_hosted, &claims);
        let old = if claims.is_empty() {
            self.by_worker.remove(&worker_id)
        } else {
            self.by_worker.insert(
                worker_id,
                WorkerAliasClaims {
                    self_hosted,
                    claims,
                },
            )
        };
        let Some(old) = old else {
            return Vec::new();
        };
        self.release_claims(old.self_hosted, &old.claims);
        old.claims
    }

    pub(super) fn drop_alias(&mut self, alias: &str) -> Vec<String> {
        let Some(dropped) = self.by_alias.remove(alias) else {
            return Vec::new();
        };
        self.by_worker.retain(|_, entry| {
            entry.claims.retain(|(claimed, _)| claimed != alias);
            !entry.claims.is_empty()
        });
        dropped.into_iter().map(|(id, _)| id).collect()
    }

    pub(super) fn self_hosted_for(&self, alias: &str, canonical_id: &str) -> Option<bool> {
        self.by_alias
            .get(alias)?
            .iter()
            .find(|(id, _)| id == canonical_id)
            .map(|(_, counts)| counts.self_hosted > 0)
    }

    pub(super) fn indexed_claimants_for<'a>(
        &'a self,
        alias: &str,
        exclude: Option<&'a str>,
        mut is_indexed: impl FnMut(&str) -> bool + 'a,
    ) -> impl Iterator<Item = (&'a str, bool)> + 'a {
        self.by_alias
            .get(alias)
            .into_iter()
            .flatten()
            .filter_map(move |(id, counts)| {
                (exclude != Some(id.as_str()) && is_indexed(id))
                    .then_some((id.as_str(), counts.self_hosted > 0))
            })
    }
}

pub(super) fn is_self_hosted(worker: &dyn Worker) -> bool {
    RuntimeProfile::of(worker.metadata().spec.runtime_type).is_self_hosted()
}

/// None for a shadow worker, so no list of a model's workers holds it.
pub(super) fn registration_models(
    worker: &Arc<dyn Worker>,
) -> (Vec<String>, Vec<(String, String)>) {
    if shadow_set(worker.as_ref()).is_some() {
        return Default::default();
    }
    let cards = worker.models();
    let mut seen_models = FxHashSet::default();
    let mut model_ids = Vec::with_capacity(cards.len().max(1));
    let mut seen_claims = FxHashSet::default();
    let mut claims = Vec::new();
    for card in cards {
        if seen_models.insert(card.id.clone()) {
            model_ids.push(card.id.clone());
        }
        for alias in card.aliases {
            if seen_claims.insert((alias.clone(), card.id.clone())) {
                claims.push((alias, card.id.clone()));
            }
        }
    }
    if model_ids.is_empty() {
        model_ids.push(worker.model_id().to_string());
    }
    (model_ids, claims)
}
