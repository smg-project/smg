use super::*;
use crate::test_support::tracked_http_gate;

#[test]
fn http_dispatch_atomic_edits_keep_each_registration_with_its_model_and_fleet() {
    use crate::{http_dispatch::HttpDrainState, test_support::ready_worker};

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let a = ready_worker("http://a:8000", "m");
    let b = ready_worker("http://b:8000", "m");
    let c = ready_worker("http://c:8000", "m");
    let id_a = registry.register(a.clone()).unwrap();
    let id_b = registry.register(b.clone()).unwrap();
    let id_c = registry.register(c.clone()).unwrap();
    let old_model = registry.generation("m");
    let old_fleet = registry.global_generation();
    let a_gate = tracked_http_gate(&old_model, &a);
    let b_gate = tracked_http_gate(&old_model, &b);
    let c_gate = tracked_http_gate(&old_model, &c);
    let response = c_gate.clone().try_reserve().unwrap().first_polled();
    let next_a = ready_worker(a.url(), "m");
    let next_b = ready_worker(b.url(), "n");
    let added = ready_worker("http://added:8000", "m");
    registry.batch_membership_atomic(5, || {
        assert!(registry.replace(&id_a, next_a.clone()));
        assert!(registry.replace(&id_b, next_b.clone()));
        registry.remove(&id_c).unwrap();
        c.set_status(WorkerStatus::Ready);
        registry.register(c.clone()).unwrap();
        registry.register(added.clone()).unwrap();
        assert!(Arc::ptr_eq(&old_model, &registry.generation("m")));
        assert!(Arc::ptr_eq(&old_fleet, &registry.global_generation()));
        assert_eq!(a_gate.state(), HttpDrainState::Superseded);
        assert_eq!(b_gate.state(), HttpDrainState::Superseded);
        assert_eq!(c_gate.state(), HttpDrainState::Stopped);
    });

    let fleet = registry.global_generation();
    let m = registry.generation("m");
    let n = registry.generation("n");
    assert_eq!(m.pool(RoutingPool::HttpRegular).len(), 3);
    assert_eq!(n.pool(RoutingPool::HttpRegular).len(), 1);
    for (worker, model) in [(&next_a, &m), (&next_b, &n), (&c, &m), (&added, &m)] {
        let gate = tracked_http_gate(model, worker);
        assert!(Arc::ptr_eq(gate, tracked_http_gate(&fleet, worker)));
        assert!(gate.clone().try_reserve().is_some());
    }
    for worker in [&a, &b, &c] {
        assert!(tracked_http_gate(&old_fleet, worker)
            .clone()
            .try_reserve()
            .is_none());
    }
    assert!(!Arc::ptr_eq(c_gate, tracked_http_gate(&m, &c)));
    drop(response);
    assert_eq!(c_gate.state(), HttpDrainState::Drained);
    assert!(tracked_http_gate(&m, &c).clone().try_reserve().is_some());
}

#[test]
fn http_dispatch_standalone_refresh_preserves_fleet_lookup_and_registration() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let worker = crate::test_support::ready_worker("http://worker:8000", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let fleet = registry.global_generation();
    let gate = tracked_http_gate(&fleet, &worker);
    let model = registry.generation("m").again();
    assert!(model.provider_index.is_none());
    assert!(Arc::ptr_eq(gate, tracked_http_gate(&model, &worker)));

    for refreshed in [fleet.again(), fleet.again_fleet(Vec::new).unwrap()] {
        let mut eligible = refreshed
            .eligible_for_model(
                "m",
                (None, None, None),
                None::<fn(Option<&ProviderType>) -> bool>,
            )
            .expect("a refreshed fleet must still support provider lookups");
        assert!(Arc::ptr_eq(eligible.next().unwrap(), &worker));
        assert!(Arc::ptr_eq(gate, tracked_http_gate(&refreshed, &worker)));
    }
}

#[test]
fn http_dispatch_mixed_pool_edits_preserve_positions_and_share_unchanged_columns() {
    use crate::test_support::ready_worker;

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let external: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://external:1")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("m"))
            .build(),
    );
    let grpc = Arc::new(
        BasicWorkerBuilder::new("grpc://other:1")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    registry.register(grpc).unwrap();
    let ext_id = registry.register(external.clone()).unwrap();
    // Removing from an all-exempt column must update its count even when the
    // model still contains non-HTTP members.
    let other_external = BasicWorkerBuilder::new("http://external:2")
        .runtime_type(RuntimeType::External)
        .model(ModelCard::new("m"))
        .build();
    let other_id = registry.register(Arc::new(other_external)).unwrap();
    registry.remove(&other_id).unwrap();
    let exempt = registry.generation("m");
    assert!(matches!(
        exempt.http_dispatch,
        Some(HttpDispatchColumn::AllExempt)
    ));
    assert!(matches!(
        exempt.http_dispatch_at(0),
        Ok(HttpDispatch::Exempt)
    ));
    assert!(matches!(
        exempt.http_dispatch_at(1),
        Err(MissingHttpDispatch)
    ));

    let a = ready_worker("http://a:1", "m");
    let b = ready_worker("http://b:1", "m");
    let id_a = registry.register(a.clone()).unwrap();
    let id_b = registry.register(b.clone()).unwrap();
    let before = registry.generation("m");
    // The model appends in registration order; the fleet iterates a map.
    // Check the first tracked slot, not just the unaffected last one.
    let a_registration = registry.observe_http_drain(&id_a).unwrap();
    let b_registration = registry.observe_http_drain(&id_b).unwrap();
    for published in [&before, &registry.global_generation()] {
        let pool = RoutingPool::HttpRegular;
        let at = published
            .pool_member_index(pool)
            .unwrap()
            .position_of(published.pool(pool), &external)
            .unwrap();
        assert!(matches!(
            published.http_dispatch_at(at),
            Ok(HttpDispatch::Exempt)
        ));
        assert!(Arc::ptr_eq(
            tracked_http_gate(published, &a),
            a_registration.gate()
        ));
        assert!(Arc::ptr_eq(
            tracked_http_gate(published, &b),
            b_registration.gate()
        ));
    }
    let gate_b = b_registration.gate();
    let slots = |snapshot: &RoutingSnapshot| match &snapshot.http_dispatch {
        Some(HttpDispatchColumn::Slots(slots)) => Arc::as_ptr(slots),
        _ => panic!("expected a slot array"),
    };
    registry.publish_again();
    assert_eq!(slots(&before), slots(&registry.generation("m")));
    registry.batch_membership_atomic(2, || {
        registry.remove(&id_a).unwrap();
        assert!(registry.replace(&ext_id, external.clone()));
    });
    let after = registry.generation("m");
    assert!(Arc::ptr_eq(gate_b, tracked_http_gate(&after, &b)));
    assert!(matches!(
        after.http_dispatch_at(1),
        Ok(HttpDispatch::Exempt)
    ));
    registry.remove(&id_b).unwrap();
    assert!(matches!(
        registry.generation("m").http_dispatch,
        Some(HttpDispatchColumn::AllExempt)
    ));
}

#[derive(Debug)]
struct Fallible(RoutingSnapshot);

thread_local! {
    static FAIL_MODEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_FLEET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Generation for Fallible {
    fn publication() -> impl Publication<Self> {
        Routed
    }

    fn of(members: Workers) -> Self {
        Self(RoutingSnapshot::of(members))
    }

    fn members(&self) -> &Workers {
        self.0.members()
    }
}

impl RoutedGeneration for Fallible {
    fn routing(&self) -> &RoutingSnapshot {
        &self.0
    }

    fn from_model(_: &str, routing: RoutingSnapshot) -> Self {
        assert!(!FAIL_MODEL.replace(false), "injected model failure");
        Self(routing)
    }

    fn from_fleet(routing: RoutingSnapshot, _: impl FnOnce() -> Vec<PublishedModelAlias>) -> Self {
        assert!(!FAIL_FLEET.replace(false), "injected fleet failure");
        Self(routing)
    }
}

#[test]
fn http_dispatch_default_routed_refresh_retains_bindings_through_the_next_edit() {
    use crate::test_support::ready_worker;

    let registry = WorkerRegistry::<Fallible>::new();
    let first = ready_worker("http://first:1", "m");
    let second = ready_worker("http://second:1", "m");
    registry.register(first.clone()).unwrap();
    let before = registry.generation("m");
    let original = tracked_http_gate(&before.0, &first);
    let model = before.again_model("m").unwrap();
    let fleet = registry.global_generation().again_fleet(Vec::new).unwrap();
    assert!(model.0.provider_index.is_none());
    assert!(fleet.0.provider_index.is_some());
    assert!(Arc::ptr_eq(original, tracked_http_gate(&model.0, &first)));
    assert!(Arc::ptr_eq(original, tracked_http_gate(&fleet.0, &first)));

    registry.publish_again();
    for snapshot in [registry.generation("m"), registry.global_generation()] {
        assert!(Arc::ptr_eq(
            original,
            tracked_http_gate(&snapshot.0, &first)
        ));
    }
    registry.register(second.clone()).unwrap();
    let model = registry.generation("m");
    let fleet = registry.global_generation();
    assert!(fleet.0.provider_index.is_some());
    assert!(model.0.provider_index.is_none());
    assert!(Arc::ptr_eq(original, tracked_http_gate(&model.0, &first)));
    assert!(Arc::ptr_eq(original, tracked_http_gate(&fleet.0, &first)));
    assert!(Arc::ptr_eq(
        tracked_http_gate(&model.0, &second),
        tracked_http_gate(&fleet.0, &second)
    ));
    assert!(!Arc::ptr_eq(original, tracked_http_gate(&model.0, &second)));
}

#[test]
fn http_dispatch_retries_failed_model_and_fleet_builds_with_the_installed_registration() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::test_support::ready_worker;

    for atomic in [false, true] {
        for fail_fleet in [false, true] {
            let registry = WorkerRegistry::<Fallible>::new();
            let old = ready_worker("http://retry:1", "m");
            let other = ready_worker("http://survivor:1", "m");
            let id = registry.register(old.clone()).unwrap();
            registry.register(other.clone()).unwrap();
            let before = registry.generation("m");
            let old_fleet = registry.global_generation();
            let new = ready_worker(old.url(), "m");
            let failed = catch_unwind(AssertUnwindSafe(|| {
                let replace = || {
                    FAIL_MODEL.set(!fail_fleet);
                    FAIL_FLEET.set(fail_fleet);
                    assert!(registry.replace(&id, new.clone()));
                };
                if atomic {
                    registry.batch_membership_atomic(2, replace);
                } else {
                    replace();
                }
            }));
            assert!(failed.is_err());
            assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &new));
            assert!(Arc::ptr_eq(&old_fleet, &registry.global_generation()));
            let mid = registry.generation("m");
            assert_eq!(Arc::ptr_eq(&before, &mid), !fail_fleet);
            assert!(tracked_http_gate(&before.0, &old)
                .clone()
                .try_reserve()
                .is_none());
            registry.publish_again();
            let recovered = registry.generation("m");
            let fleet = registry.global_generation();
            let gate = tracked_http_gate(&recovered.0, &new);
            assert!(Arc::ptr_eq(gate, tracked_http_gate(&fleet.0, &new)));
            if fail_fleet {
                assert!(Arc::ptr_eq(gate, tracked_http_gate(&mid.0, &new)));
            }
            assert!(Arc::ptr_eq(
                tracked_http_gate(&before.0, &other),
                tracked_http_gate(&recovered.0, &other)
            ));
            assert!(gate.clone().try_reserve().is_some());
        }
    }
}

#[test]
fn http_dispatch_pinned_alias_resolves_the_new_mixed_pool_during_atomic_handoff() {
    use std::{sync::mpsc, thread, time::Duration};

    use crate::test_support::{ready_worker, worker_with_model_aliases};

    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let a = worker_with_model_aliases("http://a:1", "m", &["x"], WorkerType::Regular);
    let b = worker_with_model_aliases("http://b:1", "n", &["y"], WorkerType::Regular);
    let id_a = registry.register(a.clone()).unwrap();
    let id_b = registry.register(b.clone()).unwrap();
    // Both canonical models must remain live while each loses its previous alias.
    registry
        .register(ready_worker("http://stays:1", "m"))
        .unwrap();
    let prior = registry.generation("x");
    let new_a = worker_with_model_aliases(a.url(), "n", &["x"], WorkerType::Regular);
    let new_b = ready_worker(b.url(), "p");
    let external = Arc::new(
        BasicWorkerBuilder::new("http://proxy:1")
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new("n"))
            .build(),
    );
    let grpc = Arc::new(
        BasicWorkerBuilder::new("grpc://other:1")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("n"))
            .build(),
    );
    let (reached, paused) = mpsc::channel();
    let (resume, proceed) = mpsc::channel();
    registry
        .transition_test_hooks
        .lock()
        .before_atomic_empty_remove = Some((reached, proceed));
    let pinned = thread::scope(|scope| {
        let writer = scope.spawn(|| {
            registry.batch_membership_atomic(4, || {
                assert!(registry.replace(&id_a, new_a.clone()));
                assert!(registry.replace(&id_b, new_b));
                registry.register(external).unwrap();
                registry.register(grpc).unwrap();
            });
        });
        paused.recv_timeout(Duration::from_secs(5)).unwrap();
        let alias = registry.generation("x");
        let canonical = registry.canonical_generation("n");
        resume.send(()).unwrap();
        writer.join().unwrap();
        assert!(!Arc::ptr_eq(&alias, &canonical));
        alias
    });
    assert_eq!(pinned.members().len(), 3);
    assert_eq!(pinned.pool(RoutingPool::HttpRegular).len(), 2);
    assert!(matches!(
        pinned.http_dispatch_at(1),
        Ok(HttpDispatch::Exempt)
    ));
    assert!(tracked_http_gate(&prior, &a)
        .clone()
        .try_reserve()
        .is_none());
    assert!(Arc::ptr_eq(&pinned, &registry.generation("x")));
    assert!(Arc::ptr_eq(
        tracked_http_gate(&pinned, &new_a),
        tracked_http_gate(&registry.global_generation(), &new_a)
    ));
}
