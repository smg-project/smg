//! Dispatch bindings belong to live registrations, not to the runtime shared by replacements.

use std::sync::Arc;

pub mod http;

pub(super) use self::http::HttpDispatchColumn;
use self::http::{HttpDispatchGate, HttpDispatchSlots};
use super::{FleetUpdate, Generation, Publication, RegisteredWorker, Worker, WorkerStatus};

#[derive(Debug, Clone)]
pub(super) enum Dispatch {
    Untracked,
    Http(Arc<HttpDispatchGate>),
}

impl Dispatch {
    pub(super) fn for_worker<G: Generation>(worker: &dyn Worker, update: &mut FleetUpdate) -> Self {
        G::publication()
            .on_routed(|| {
                HttpDispatchGate::for_regular_worker(worker, || update.next_registration_revision())
                    .map(Self::Http)
            })
            .unwrap_or(Self::Untracked)
    }

    /// The caller holds the worker mutation lock, but no gate lock spans the status write.
    pub(super) fn apply_transition(&self, next: WorkerStatus, publish: impl FnOnce()) -> bool {
        if let Self::Http(gate) = self {
            if next != WorkerStatus::Draining {
                return gate.resume_after(publish);
            }
            gate.pause();
        }
        publish();
        true
    }

    /// A refresh of the same live handle keeps its binding. A distinct successor never does.
    pub(super) fn prepare_replacement(&self, same_handle: bool, status: WorkerStatus) -> bool {
        match self {
            Self::Untracked => false,
            Self::Http(gate) if same_handle => {
                if status == WorkerStatus::Draining {
                    gate.pause();
                }
                true
            }
            Self::Http(gate) => {
                gate.supersede();
                false
            }
        }
    }

    pub(super) fn fence(&self) {
        if let Self::Http(gate) = self {
            gate.fence();
        }
    }
}

/// Bindings follow the same edits as membership. A missing binding invalidates the column,
/// never the worker list. A batch that unwinds can publish the same projection again.
#[derive(Debug)]
pub(super) struct DispatchProjection {
    http_regular: Option<HttpDispatchSlots>,
}

impl DispatchProjection {
    pub(super) fn new<G: Generation>() -> Self {
        Self {
            http_regular: G::publication().on_routed(|| Some(HttpDispatchSlots::AllExempt(0))),
        }
    }

    pub(super) fn from_generation<G: Generation>(previous: &G) -> Self {
        Self {
            http_regular: G::publication()
                .routing(previous)
                .and_then(HttpDispatchSlots::from_snapshot),
        }
    }

    pub(super) fn push_member(&mut self, row: &RegisteredWorker) {
        if let Some(slots) = &mut self.http_regular {
            if slots.push_member(row).is_err() {
                self.http_regular = None;
            }
        }
    }

    pub(super) fn remove_member(&mut self, members: &[Arc<dyn Worker>], index: usize) {
        if let Some(slots) = &mut self.http_regular {
            slots.remove_member(members, index);
        }
    }

    pub(super) fn finish_http_regular(&mut self, pool_len: usize) -> Option<HttpDispatchColumn> {
        self.http_regular.as_mut()?.finish(pool_len)
    }
}

#[cfg(test)]
mod tests {
    use std::{
        thread,
        time::{Duration, Instant},
    };

    use super::*;
    use crate::{
        http_dispatch::{HttpDrainState, MissingHttpDispatch},
        registry::{RoutingPool, RoutingSnapshot, WorkerId, WorkerRegistry},
        test_support::{ready_worker, BasicWorkerBuilder, Members},
        worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType},
    };

    impl WorkerRegistry<RoutingSnapshot> {
        /// Close admission without detaching the worker so late probes can still reach it.
        pub(crate) fn fence_registration_for_test(&self, id: &WorkerId) {
            let lock = self.mutation_lock_for(id);
            let _guard = lock.lock();
            self.registration(id).unwrap().dispatch.fence();
        }
    }

    fn gate(registry: &WorkerRegistry<RoutingSnapshot>, id: &WorkerId) -> Arc<HttpDispatchGate> {
        let Dispatch::Http(gate) = registry.registration(id).unwrap().dispatch else {
            panic!("expected a tracked HTTP registration");
        };
        gate
    }

    #[test]
    fn http_dispatch_missing_binding_invalidates_the_whole_column_not_the_membership() {
        let mut update = FleetUpdate::default();
        let external = Arc::new(
            BasicWorkerBuilder::new("http://external:8000")
                .runtime_type(RuntimeType::External)
                .build(),
        );
        let rows = [
            RegisteredWorker::new::<RoutingSnapshot>(
                ready_worker("http://tracked:8000", "m"),
                &mut update,
            ),
            RegisteredWorker::new::<Members>(ready_worker("http://missing:8000", "m"), &mut update),
            RegisteredWorker::new::<RoutingSnapshot>(external, &mut update),
        ];
        let mut projection = DispatchProjection::new::<RoutingSnapshot>();
        let members = rows.map(|row| {
            projection.push_member(&row);
            row.worker
        });
        let members: Arc<[Arc<dyn Worker>]> = Arc::from(members);
        let mut short = DispatchProjection::new::<RoutingSnapshot>();
        for snapshot in [
            RoutingSnapshot::of(Arc::clone(&members)),
            RoutingSnapshot::of_fleet(Arc::clone(&members)).with_dispatch(&mut projection),
            RoutingSnapshot::of(members).with_dispatch(&mut short),
        ] {
            assert_eq!(snapshot.pool(RoutingPool::HttpRegular).len(), 3);
            for position in 0..3 {
                assert!(matches!(
                    snapshot.http_dispatch_at(position),
                    Err(MissingHttpDispatch)
                ));
            }
        }
    }

    #[test]
    fn http_dispatch_only_routed_regular_http_registrations_consume_revisions() {
        let membership = WorkerRegistry::<Members>::new();
        let worker = ready_worker("http://regular:8000", "m");
        let id = membership.register(worker.clone()).unwrap();
        assert!(matches!(
            membership.registration(&id).unwrap().dispatch,
            Dispatch::Untracked
        ));

        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for builder in [
            BasicWorkerBuilder::new("grpc://grpc:8000").connection_mode(ConnectionMode::Grpc),
            BasicWorkerBuilder::new("http://prefill:8000").worker_type(WorkerType::Prefill),
            BasicWorkerBuilder::new("http://decode:8000").worker_type(WorkerType::Decode),
            BasicWorkerBuilder::new("http://external:8000").runtime_type(RuntimeType::External),
        ] {
            let id = registry.register(Arc::new(builder.build())).unwrap();
            assert!(matches!(
                registry.registration(&id).unwrap().dispatch,
                Dispatch::Untracked
            ));
        }
        let id = registry.register(worker).unwrap();
        assert_eq!(gate(&registry, &id).registration_revision(), 1);
    }

    #[test]
    fn http_dispatch_refresh_and_rejected_writes_keep_the_live_registration() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = ready_worker("http://refresh:8000", "m");
        let id = registry.register(worker.clone()).unwrap();
        let first = gate(&registry, &id);
        worker.raise_revision_to(100);
        assert_eq!(registry.register_or_replace(worker.clone()), id);
        assert_eq!(worker.revision(), 100);
        assert!(!registry.replace(&id, ready_worker("http://other:8000", "m")));
        assert!(!registry.replace_claiming_local(&id, ready_worker(worker.url(), "m"), 99));
        assert!(registry.remove_if(&id, |_| false).is_none());
        assert!(registry.remove_remote(&id).is_none());
        assert!(first.clone().try_reserve().is_some());
        registry
            .transition_status(&id, WorkerStatus::Draining)
            .unwrap();
        assert!(!registry.replace_claiming_local_unless_draining(
            &id,
            ready_worker(worker.url(), "m"),
            worker.revision(),
        ));
        assert!(Arc::ptr_eq(&first, &gate(&registry, &id)));
        assert_eq!(first.state(), HttpDrainState::Pending);
        assert!(first.clone().try_reserve().is_none());
        assert_eq!(
            registry.register_or_replace_clearing_drain(ready_worker(worker.url(), "m")),
            id
        );
        assert_eq!(first.state(), HttpDrainState::Superseded);
        let next = gate(&registry, &id);
        assert_eq!(
            next.registration_revision(),
            first.registration_revision() + 1
        );
        assert!(next.try_reserve().is_some());
    }

    #[test]
    fn http_dispatch_refuses_reservations_during_both_status_writes() {
        let gate = HttpDispatchGate::new(1);
        let dispatch = Dispatch::Http(gate.clone());
        let check_paused = || assert!(gate.clone().try_reserve().is_none());
        assert!(dispatch.apply_transition(WorkerStatus::Draining, check_paused));
        assert!(dispatch.apply_transition(WorkerStatus::Ready, check_paused));
        assert!(gate.try_reserve().is_some());
    }

    #[test]
    fn http_dispatch_recovery_respects_revision_and_preserves_outstanding_work() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = ready_worker("http://recover:8000", "m");
        let id = registry.register(worker.clone()).unwrap();
        let selected = gate(&registry, &id);
        let response = selected.clone().try_reserve().unwrap().first_polled();
        let revision = worker.revision();
        assert_eq!(
            registry.transition_status_if_revision(&id, revision, WorkerStatus::Draining),
            Some((WorkerStatus::Ready, WorkerStatus::Draining))
        );
        worker.raise_revision_to(revision + 1);
        assert_eq!(
            registry.transition_status_if_revision(&id, revision, WorkerStatus::Ready),
            None
        );
        assert_eq!(
            registry.register_or_replace_clearing_drain(worker.clone()),
            id
        );
        assert_eq!(worker.status(), WorkerStatus::Draining);
        assert!(selected.clone().try_reserve().is_none());
        assert_eq!(
            registry.transition_status_if_revision(&id, worker.revision(), WorkerStatus::Ready),
            Some((WorkerStatus::Draining, WorkerStatus::Ready))
        );
        assert!(selected.clone().try_reserve().is_some());
        registry.remove(&id).unwrap();
        assert_eq!(selected.state(), HttpDrainState::Stopped);
        drop(response);
        assert_eq!(selected.state(), HttpDrainState::Drained);
    }

    #[test]
    fn http_dispatch_recovery_and_removal_serialize_on_the_same_worker_id() {
        for recover_first in [true, false] {
            let registry = WorkerRegistry::<RoutingSnapshot>::new();
            let worker = ready_worker("http://recover-remove:8000", "m");
            let id = registry.register(worker.clone()).unwrap();
            let selected = gate(&registry, &id);
            registry
                .transition_status(&id, WorkerStatus::Draining)
                .unwrap();

            // Both callbacks run under the ID lock. Hold the first writer until the map,
            // the writer and its contender all have a reference to that lock.
            let wait_for_contender = || {
                let deadline = Instant::now() + Duration::from_secs(5);
                while registry.mutation_lock_strong_count(&id) < 3 {
                    assert!(
                        Instant::now() < deadline,
                        "second writer did not reach the lock"
                    );
                    thread::yield_now();
                }
                assert!(selected.clone().try_reserve().is_none());
            };
            thread::scope(|scope| {
                if recover_first {
                    let recovered = registry.apply_if_revision(&id, worker.revision(), |_| {
                        scope.spawn(|| {
                            registry
                                .remove_if(&id, |current| {
                                    assert_eq!(current.status(), WorkerStatus::Ready);
                                    assert!(selected.clone().try_reserve().is_some());
                                    true
                                })
                                .unwrap();
                        });
                        wait_for_contender();
                        ((), Some(WorkerStatus::Ready))
                    });
                    assert_eq!(
                        recovered,
                        Some(((), Some((WorkerStatus::Draining, WorkerStatus::Ready))))
                    );
                } else {
                    registry
                        .remove_if(&id, |_| {
                            scope.spawn(|| {
                                assert_eq!(
                                    registry.transition_status(&id, WorkerStatus::Ready),
                                    None
                                );
                            });
                            wait_for_contender();
                            true
                        })
                        .unwrap();
                    assert_eq!(worker.status(), WorkerStatus::Draining);
                }
            });
            assert_eq!(selected.state(), HttpDrainState::Drained);
            assert!(selected.try_reserve().is_none());
        }
    }

    #[test]
    fn http_dispatch_initial_and_inherited_drains_pause_independent_registrations() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = ready_worker("http://inherit:8000", "m");
        worker.set_status(WorkerStatus::Draining);
        let id = registry.register(worker.clone()).unwrap();
        let first = gate(&registry, &id);
        assert_eq!(first.state(), HttpDrainState::Pending);
        assert!(first.clone().try_reserve().is_none());
        first.fence();

        let successor = ready_worker(worker.url(), "m");
        assert!(registry.replace(&id, successor.clone()));
        let next = gate(&registry, &id);
        assert_eq!(successor.status(), WorkerStatus::Draining);
        assert_eq!(next.state(), HttpDrainState::Pending);
        assert!(next.clone().try_reserve().is_none());
        assert_eq!(
            registry.transition_status(&id, WorkerStatus::Pending),
            Some((WorkerStatus::Draining, WorkerStatus::Pending))
        );
        assert!(next.clone().try_reserve().is_some());
        assert_eq!(
            registry.transition_status(&id, WorkerStatus::Ready),
            Some((WorkerStatus::Pending, WorkerStatus::Ready))
        );
        assert!(next.try_reserve().is_some());
        assert_eq!(first.state(), HttpDrainState::Drained);
        assert!(first.try_reserve().is_none());
    }

    #[test]
    fn http_dispatch_a_terminal_gate_vetoes_status_writes_and_events() {
        for fenced in [true, false] {
            let registry = WorkerRegistry::<RoutingSnapshot>::new();
            let worker = ready_worker("http://veto:8000", "m");
            let id = registry.register(worker.clone()).unwrap();
            let selected = gate(&registry, &id);
            registry
                .transition_status(&id, WorkerStatus::Draining)
                .unwrap();
            if fenced {
                selected.fence();
            } else {
                selected.supersede();
            }
            let mut events = registry.subscribe_events();
            assert_eq!(registry.transition_status(&id, WorkerStatus::Pending), None);
            assert_eq!(
                registry.transition_status_if_revision(&id, worker.revision(), WorkerStatus::Ready),
                None
            );
            assert_eq!(
                registry.apply_if_revision(&id, worker.revision(), |w| {
                    (w.status(), Some(WorkerStatus::NotReady))
                }),
                Some((WorkerStatus::Draining, None))
            );
            assert_eq!(worker.status(), WorkerStatus::Draining);
            assert!(events.try_recv().is_err());
            assert!(selected.try_reserve().is_none());
        }
    }

    #[test]
    fn http_dispatch_refresh_cannot_promote_a_fenced_unprobed_worker() {
        for fenced in [false, true] {
            let registry = WorkerRegistry::<RoutingSnapshot>::new();
            let worker = ready_worker("http://unprobed:8000", "m");
            worker.set_status(WorkerStatus::NotReady);
            let id = registry.register(worker.clone()).unwrap();
            let selected = gate(&registry, &id);
            if fenced {
                selected.fence();
            }
            assert!(registry.replace_claiming_local(&id, worker.clone(), worker.revision()));
            let expected = if fenced {
                WorkerStatus::NotReady
            } else {
                WorkerStatus::Ready
            };
            assert_eq!(worker.status(), expected);
            assert!(Arc::ptr_eq(&selected, &gate(&registry, &id)));
            assert_eq!(selected.try_reserve().is_some(), !fenced);
        }
    }

    #[test]
    fn http_dispatch_a_fence_vetoes_a_deferred_ready_promotion() {
        for fenced in [false, true] {
            let registry = WorkerRegistry::<RoutingSnapshot>::new();
            let url = "http://deferred:8000";
            let id = registry.register(ready_worker(url, "old")).unwrap();
            registry
                .transition_status(&id, WorkerStatus::Failed)
                .unwrap();
            let successor = ready_worker(url, "new");
            let selected = registry.batch_membership_atomic(2, || {
                assert_eq!(
                    registry.register_or_replace_clearing_drain(successor.clone()),
                    id
                );
                assert_eq!(successor.status(), WorkerStatus::Failed);
                let selected = gate(&registry, &id);
                if fenced {
                    selected.fence();
                }
                selected
            });
            if fenced {
                assert_eq!(successor.status(), WorkerStatus::Failed);
                assert!(selected.try_reserve().is_none());
            } else {
                assert_eq!(successor.status(), WorkerStatus::Ready);
                assert!(selected.try_reserve().is_some());
            }
        }
    }

    #[test]
    fn http_dispatch_same_handle_upserts_preserve_a_permanent_fence() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = ready_worker("http://same:8000", "m");
        let id = registry.register(worker.clone()).unwrap();
        let first = gate(&registry, &id);
        registry
            .transition_status(&id, WorkerStatus::Draining)
            .unwrap();
        first.fence();
        assert_eq!(registry.register_or_replace(worker.clone()), id);
        assert_eq!(
            registry.register_or_replace_clearing_drain(worker.clone()),
            id
        );
        assert_eq!(
            registry.register_or_replace_starting_anew(worker.clone(), true),
            id
        );
        assert_eq!(worker.status(), WorkerStatus::Draining);
        assert!(Arc::ptr_eq(&first, &gate(&registry, &id)));
        assert_eq!(first.state(), HttpDrainState::Drained);
        assert!(first.try_reserve().is_none());
    }

    #[test]
    fn http_dispatch_replacement_cannot_claim_a_fenced_predecessors_work() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let url = "http://fenced:8000";
        let id = registry.register(ready_worker(url, "m")).unwrap();
        let old = gate(&registry, &id);
        let response = old.clone().try_reserve().unwrap().first_polled();
        old.fence();
        assert!(registry.replace(&id, ready_worker(url, "m")));
        let next = gate(&registry, &id);
        let next_response = next.clone().try_reserve().unwrap().first_polled();
        assert_eq!(old.state(), HttpDrainState::Stopped);
        drop(response);
        assert_eq!(old.state(), HttpDrainState::Drained);
        assert_eq!(next.state(), HttpDrainState::Pending);
        drop(next_response);
    }

    #[test]
    fn http_dispatch_replacement_reclassifies_transport_and_role_at_the_same_url() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let url = "http://reclassified:8000";
        let id = registry.register(ready_worker(url, "m")).unwrap();
        for builder in [
            BasicWorkerBuilder::new(url).connection_mode(ConnectionMode::Grpc),
            BasicWorkerBuilder::new(url).runtime_type(RuntimeType::External),
            BasicWorkerBuilder::new(url).worker_type(WorkerType::Decode),
            BasicWorkerBuilder::new(url).worker_type(WorkerType::Prefill),
        ] {
            let old = gate(&registry, &id);
            assert!(registry.replace(&id, Arc::new(builder.build())));
            assert_eq!(old.state(), HttpDrainState::Superseded);
            assert!(matches!(
                registry.registration(&id).unwrap().dispatch,
                Dispatch::Untracked
            ));
            assert!(registry.replace(&id, ready_worker(url, "m")));
            let next = gate(&registry, &id);
            assert_eq!(
                next.registration_revision(),
                old.registration_revision() + 1
            );
            assert!(next.try_reserve().is_some());
        }
    }

    #[test]
    fn http_dispatch_atomic_replacement_retires_only_the_predecessor() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let url = "http://replace:8000";
        let worker = ready_worker(url, "m");
        let id = registry.register(worker.clone()).unwrap();
        let first = gate(&registry, &id);
        let second = registry.batch_membership_atomic(2, || {
            assert!(registry.replace(&id, ready_worker(url, "m")));
            let second = gate(&registry, &id);
            assert_eq!(first.state(), HttpDrainState::Superseded);
            assert!(first.clone().try_reserve().is_none());
            assert!(registry.replace(&id, worker));
            second
        });
        let current = gate(&registry, &id);
        assert!(first.registration_revision() < second.registration_revision());
        assert!(second.registration_revision() < current.registration_revision());
        assert_eq!(second.state(), HttpDrainState::Superseded);
        assert!(current.try_reserve().is_some());
    }

    #[test]
    fn http_dispatch_detach_and_rejoin_of_the_same_handle_isolates_live_work() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let other = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = ready_worker("http://rejoin:8000", "m");
        let id = registry.register(worker.clone()).unwrap();
        let first = gate(&registry, &id);
        let response = first.clone().try_reserve().unwrap().first_polled();
        registry.remove(&id).unwrap();
        assert_eq!(first.state(), HttpDrainState::Stopped);
        assert!(first.clone().try_reserve().is_none());
        worker.set_status(WorkerStatus::Ready);
        let next_id = registry.register(worker.clone()).unwrap();
        let next = gate(&registry, &next_id);
        assert_ne!(first.registration_revision(), next.registration_revision());
        let other_id = other.register(worker).unwrap();
        assert_ne!(
            registry.http_dispatch_instance_id(),
            other.http_dispatch_instance_id()
        );
        assert_eq!(
            first.registration_revision(),
            gate(&other, &other_id).registration_revision()
        );
        drop(response);
        assert_eq!(first.state(), HttpDrainState::Drained);
        assert!(next.try_reserve().is_some());
        assert!(gate(&other, &other_id).try_reserve().is_some());
    }

    #[test]
    fn http_dispatch_detach_fences_before_a_concurrent_rejoin() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let url = "http://concurrent-rejoin:8000";
        let id = registry.register(ready_worker(url, "m")).unwrap();
        let old = gate(&registry, &id);
        let response = old.clone().try_reserve().unwrap().first_polled();
        let (detached, resume) = registry.arm_after_worker_leave_pause();
        let (deindexing, finish) = registry.arm_before_secondary_deindex_pause();
        let next_id = thread::scope(|scope| {
            let removal = scope.spawn(|| registry.remove(&id));
            detached.recv_timeout(Duration::from_secs(5)).unwrap();
            assert!(old.clone().try_reserve().is_none());
            assert_eq!(old.state(), HttpDrainState::Stopped);
            resume.send(()).unwrap();

            // The URL is free, but the predecessor still has secondary indexes to clean up.
            deindexing.recv_timeout(Duration::from_secs(5)).unwrap();
            let next_id = registry.register(ready_worker(url, "m")).unwrap();
            finish.send(()).unwrap();
            assert!(removal.join().unwrap().is_some());
            next_id
        });
        assert_ne!(id, next_id);
        let next = gate(&registry, &next_id);
        assert_ne!(old.registration_revision(), next.registration_revision());
        drop(response);
        assert_eq!(old.state(), HttpDrainState::Drained);
        assert!(next.try_reserve().is_some());
    }

    #[test]
    fn http_dispatch_a_retained_gate_does_not_retain_the_worker() {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        let worker = ready_worker("http://retired:8000", "m");
        let weak = Arc::downgrade(&worker);
        let id = registry.register(worker).unwrap();
        let retired = gate(&registry, &id);
        drop(registry.remove(&id).unwrap());
        assert!(weak.upgrade().is_none());
        assert_eq!(retired.state(), HttpDrainState::Drained);
        let weak_gate = Arc::downgrade(&retired);
        drop(retired);
        assert!(weak_gate.upgrade().is_none());
    }
}
