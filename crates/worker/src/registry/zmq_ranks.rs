use std::{collections::HashMap, sync::Arc};

use super::{Generation, WorkerId, WorkerOrigin, WorkerRegistry};
use crate::{
    identity::{
        basic::{BasicWorker, Worker, ZmqRankDiscovery},
        builder::{rank_url, BasicWorkerBuilder},
    },
    worker::WorkerStatus,
    workflow::{labels_for_rank, report_for_rank},
};

type RegisteredRank = (WorkerId, Arc<dyn Worker>);

impl<G: Generation> WorkerRegistry<G> {
    /// The label refresh runs behind the registration job, so a cancelled registration never
    /// expands.
    pub fn expand_connected_zmq_ranks(
        &self,
        id: &WorkerId,
        revision: u64,
        source: &Arc<dyn Worker>,
    ) -> Result<Vec<RegisteredRank>, String> {
        let Some(basic) = source.as_any().downcast_ref::<BasicWorker>() else {
            return Ok(Vec::new());
        };
        let Some(size) = basic.discovered_zmq_ranks() else {
            return Ok(Vec::new());
        };
        let report = &basic.metadata.discovered_labels;
        let labels = &basic.metadata.spec.labels;
        let explicit: HashMap<_, _> = labels
            .iter()
            .filter(|(k, v)| report.get(*k) != Some(*v))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut ranks = Vec::with_capacity(size);
        for rank in 0..size {
            let dp = Some((rank, size));
            let builder: BasicWorkerBuilder = BasicWorkerBuilder::carrying(source);
            let worker = builder
                .dp_config(rank, size)
                .shared_engine_connection(Arc::clone(&basic.engine_connection))
                .connect_signal_tx(self.connect_signal_sender())
                .zmq_rank_discovery(ZmqRankDiscovery::Expanded {
                    id: id.clone(),
                    revision,
                })
                .labels(labels_for_rank(labels, dp, &explicit))
                .discovered_labels(report_for_rank(report, dp, labels))
                .status(WorkerStatus::Pending)
                .build();
            worker.set_completion_sink(source.completion_sink());
            ranks.push(Arc::new(worker) as Arc<dyn Worker>);
        }

        // Hold the original worker's mutation lock from the last identity check through publication
        // and retirement.
        let mut published = Vec::with_capacity(size);
        let mut conflict = None;
        let mut retire = |held: &Arc<dyn Worker>, effective_revision: u64| {
            if !Arc::ptr_eq(source, held)
                || effective_revision != revision
                || held.status() == WorkerStatus::Draining
                || self.origin_of(id) != Some(WorkerOrigin::Local)
                || basic.discovered_zmq_ranks() != Some(size)
            {
                return false;
            }
            for rank in &ranks {
                if let Some(rank_id) =
                    self.register_inner(Arc::clone(rank), WorkerOrigin::Local, false)
                {
                    published.push((rank_id, Arc::clone(rank)));
                } else {
                    for (rank_id, rank) in published.drain(..) {
                        self.remove_if(&rank_id, |held| Arc::ptr_eq(&rank, held));
                    }
                    conflict = Some(rank.redacted_url().to_owned());
                    return false;
                }
            }
            true
        };
        self.remove_inner(id, None, Some(&mut retire), true);
        if let Some(url) = conflict {
            return Err(format!(
                "Cannot expose the engine ranks of {}: {url} is already registered",
                source.redacted_url()
            ));
        }
        Ok(published)
    }

    /// Test the ID as well as the URL: a removal must leave a newer registration alone.
    pub(super) fn release_empty_zmq_group(&self, rank: &Arc<dyn Worker>) {
        let Some(basic) = rank.as_any().downcast_ref::<BasicWorker>() else {
            return;
        };
        let ZmqRankDiscovery::Expanded { id, .. } = &basic.zmq_rank_discovery else {
            return;
        };
        if self.workers.contains_key(id) {
            return;
        }
        let base = rank.base_url();
        // A departed rank URL can be registered again as a literal IPC path.
        // Only surviving members of this registration keep its ID reserved.
        let has_ranks = (0..rank.dp_size().unwrap_or(0)).any(|i| {
            let Some(worker) = self.get_by_url(&rank_url(base, i)) else {
                return false;
            };
            let Some(basic) = worker.as_any().downcast_ref::<BasicWorker>() else {
                return false;
            };
            matches!(&basic.zmq_rank_discovery, ZmqRankDiscovery::Expanded { id: parent, .. } if parent == id)
        });
        if !has_ranks {
            let released = self.url_to_id.remove_if(base, |_, bound| {
                bound == id && !self.workers.contains_key(bound)
            });
            if released.is_some() {
                self.worker_mutation_locks
                    .remove_if(id, |_, lock| Arc::strong_count(lock) == 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        identity::basic::ConnectionMode,
        test_support::{BasicWorkerBuilder, Members, ScriptedAnswers},
    };

    fn pending_group() -> (WorkerRegistry<Members>, WorkerId, Arc<dyn Worker>) {
        let registry = WorkerRegistry::new();
        let report = HashMap::from([
            ("max_num_seqs".to_owned(), "8".to_owned()),
            ("attn_dp_size".to_owned(), "2".to_owned()),
        ]);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/decodes")
                .connection_mode(ConnectionMode::Zmq)
                .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
                .labels(report.clone())
                .discovered_labels(report)
                .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake)
                .build(),
        );
        let id = registry.register(Arc::clone(&worker)).unwrap();
        (registry, id, worker)
    }

    #[test]
    fn discovered_ranks_keep_the_live_connection_and_the_groups_id() {
        let (registry, id, source) = pending_group();
        let connection = source.engine_connection_if_initialized().unwrap();
        let ranks = registry
            .expand_connected_zmq_ranks(&id, source.revision(), &source)
            .unwrap();
        assert_eq!(ranks.len(), 2);
        assert!(registry.get(&id).is_none());
        assert_eq!(registry.get_url_by_id(&id).as_deref(), Some(source.url()));
        for (rank, (_, worker)) in ranks.iter().enumerate() {
            assert_eq!(worker.dp_rank(), Some(rank));
            assert_eq!(worker.dp_size(), Some(2));
            assert_eq!(worker.max_running_requests(), Some(4));
            assert_eq!(worker.status(), WorkerStatus::Pending);
            assert!(Arc::ptr_eq(
                &connection,
                &worker.engine_connection_if_initialized().unwrap()
            ));
        }
        registry.remove(&ranks[0].0).unwrap();
        assert_eq!(registry.get_url_by_id(&id).as_deref(), Some(source.url()));
        let literal = registry
            .register(Arc::new(BasicWorkerBuilder::new(ranks[0].1.url()).build()))
            .unwrap();
        registry.remove(&ranks[1].0).unwrap();
        assert!(registry.get_url_by_id(&id).is_none());
        assert!(registry.get(&literal).is_some());
    }

    #[test]
    fn a_conflicting_rank_or_stale_refresh_keeps_the_pending_worker() {
        let (registry, id, source) = pending_group();
        assert!(registry
            .expand_connected_zmq_ranks(&id, source.revision() + 1, &source)
            .unwrap()
            .is_empty());
        let other = Arc::new(BasicWorkerBuilder::new(rank_url(source.url(), 1)).build());
        let occupied = registry.register(other).unwrap();
        assert!(registry
            .expand_connected_zmq_ranks(&id, source.revision(), &source)
            .is_err());
        assert!(registry.get_by_url(&rank_url(source.url(), 0)).is_none());
        assert!(registry.get(&occupied).is_some());
        assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &source));
    }

    #[test]
    fn discovered_ranks_carry_explicit_card_fields() {
        use crate::{
            identity::basic::ExplicitCardFields, model_card::ModelCard,
            workflow::card_for_worker_labels,
        };

        let registry: WorkerRegistry<Members> = WorkerRegistry::new();
        let before = HashMap::from([
            ("model_type".to_owned(), "llama".to_owned()),
            ("max_model_len".to_owned(), "4096".to_owned()),
        ]);
        let now = HashMap::from([
            ("model_type".to_owned(), "qwen3".to_owned()),
            ("max_model_len".to_owned(), "8192".to_owned()),
        ]);
        let own = ModelCard::new("m").with_hf_model_type("llama");
        let mut builder = BasicWorkerBuilder::new("ipc:///tmp/decodes")
            .connection_mode(ConnectionMode::Zmq)
            .engine_connection(ScriptedAnswers::reporting_zmq_ranks(2))
            .model(own.clone().with_context_length(4096))
            .labels(before.clone())
            .discovered_labels(before.clone())
            .zmq_rank_discovery(ZmqRankDiscovery::AwaitingHandshake);
        builder.explicit_card_fields = ExplicitCardFields::from_operator_card(&own);
        let source: Arc<dyn Worker> = Arc::new(builder.build());
        let id = registry.register(Arc::clone(&source)).unwrap();

        let ranks = registry
            .expand_connected_zmq_ranks(&id, source.revision(), &source)
            .unwrap();
        assert_eq!(ranks.len(), 2);
        for (_, rank) in ranks {
            let card = rank.models().remove(0);
            let (next, changed) = card_for_worker_labels(rank.as_ref(), &card, &before, &now);
            assert_eq!(next.hf_model_type.as_deref(), Some("llama"));
            assert_eq!(next.context_length, Some(8192));
            assert_eq!(changed, vec!["context_length"]);
        }
    }
}
