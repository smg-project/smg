use super::*;
use crate::{
    dispatch::DrainState,
    registry::PublishedModelAlias,
    test_support::{fence_http, ready_worker, tracked_http_gate},
};

fn external_worker(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .runtime_type(RuntimeType::External)
            .model(ModelCard::new(model))
            .build(),
    )
}

fn grpc_worker(model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("grpc://other:1")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(model))
            .build(),
    )
}

fn assert_exempt(snapshot: &RoutingSnapshot, at: usize) {
    assert!(matches!(
        snapshot.http_dispatch_at(at),
        Ok(HttpDispatch::Exempt)
    ));
}

#[test]
fn http_dispatch_atomic_edits_keep_each_registration_with_its_model_and_fleet() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let [a, b, c] =
        ["http://a:8000", "http://b:8000", "http://c:8000"].map(|url| ready_worker(url, "m"));
    let [id_a, id_b, id_c] = [&a, &b, &c].map(|worker| registry.register(worker.clone()).unwrap());
    let old_model = registry.generation("m");
    let old_fleet = registry.global_generation();
    let [a_gate, b_gate, c_gate] = [&a, &b, &c].map(|worker| tracked_http_gate(&old_model, worker));
    let response = c_gate.clone().try_reserve().unwrap().first_polled();
    let next_a = ready_worker(a.url(), "m");
    let next_b = ready_worker(b.url(), "n");
    let added = ready_worker("http://added:8000", "m");
    fence_http(&registry, c.url());
    registry.batch_membership_atomic(5, || {
        assert!(registry.replace(&id_a, next_a.clone()));
        assert!(registry.replace(&id_b, next_b.clone()));
        registry.remove(&id_c).unwrap();
        c.set_status(WorkerStatus::Ready);
        registry.register(c.clone()).unwrap();
        registry.register(added.clone()).unwrap();
        assert!(Arc::ptr_eq(&old_model, &registry.generation("m")));
        assert!(Arc::ptr_eq(&old_fleet, &registry.global_generation()));
        assert_eq!(a_gate.state(), DrainState::Superseded);
        assert_eq!(b_gate.state(), DrainState::Superseded);
        assert_eq!(c_gate.state(), DrainState::Stopped);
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
        let old = tracked_http_gate(&old_fleet, worker);
        assert_eq!(old.clone().try_reserve().is_none(), Arc::ptr_eq(worker, &c));
    }
    // Rebuilding the old generation must not give it the same Arc's new gate.
    assert!(Arc::ptr_eq(
        c_gate,
        tracked_http_gate(&old_model.again(), &c)
    ));
    let refreshed = old_fleet.again();
    assert!(Arc::ptr_eq(c_gate, tracked_http_gate(&refreshed, &c)));
    assert!(refreshed
        .eligible_for_model(
            "m",
            (None, None, None),
            None::<fn(Option<&ProviderType>) -> bool>,
        )
        .unwrap()
        .any(|worker| Arc::ptr_eq(worker, &c)));
    assert!(!Arc::ptr_eq(c_gate, tracked_http_gate(&m, &c)));
    drop(response);
    assert_eq!(c_gate.state(), DrainState::Drained);
    assert!(tracked_http_gate(&m, &c).clone().try_reserve().is_some());
}

#[test]
fn http_dispatch_mixed_pools_bind_in_final_order_across_rebuilds() {
    let registry = WorkerRegistry::<Fallible>::new();
    let a = ready_worker("http://a:1", "m");
    let b = ready_worker("http://b:1", "m");
    let external = external_worker("http://external:1", "m");
    let id_a = registry.register(a.clone()).unwrap();
    let id_b = registry.batch_membership(3, || {
        registry.register(grpc_worker("m")).unwrap();
        registry.register(external.clone()).unwrap();
        registry.register(b.clone()).unwrap()
    });
    let [first, last] = [&id_a, &id_b].map(|id| registry.observe_http_drain(id).unwrap());
    let check = || {
        let model = registry.generation("m");
        let fleet = registry.global_generation();
        assert_exempt(&model.0, 1);
        assert!(model.0.provider_index.is_none());
        assert!(fleet.0.provider_index.is_some());
        for published in [&model.0, &fleet.0] {
            assert_eq!(published.pool(RoutingPool::HttpRegular).len(), 3);
            assert!(matches!(
                published.http_dispatch_for(&external),
                Ok(HttpDispatch::Exempt)
            ));
            for (worker, registration) in [(&a, &first), (&b, &last)] {
                assert!(Arc::ptr_eq(
                    tracked_http_gate(published, worker),
                    registration.gate()
                ));
            }
        }
    };
    check();
    registry.publish_again();
    check();

    registry.remove(&id_a).unwrap();
    let model = registry.generation("m");
    assert_exempt(&model.0, 0);
    assert!(Arc::ptr_eq(last.gate(), tracked_http_gate(&model.0, &b)));
    let reversed = RoutingSnapshot::of(model.members().iter().rev().cloned().collect());
    reversed.inherit_dispatch(&model.0);
    assert!(matches!(
        reversed.http_dispatch_for(&b),
        Err(MissingHttpDispatch)
    ));
}

#[derive(Debug)]
struct Fallible(RoutingSnapshot);

thread_local! {
    static FAIL_MODEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_FLEET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Generation for Fallible {
    fn of(members: Workers) -> Self {
        Self(RoutingSnapshot::of(members))
    }

    fn of_model(_: &str, members: &Workers) -> Option<Self> {
        assert!(!FAIL_MODEL.replace(false), "injected model failure");
        Some(Self::of(Arc::clone(members)))
    }

    fn of_fleet(members: &Workers, _: impl FnOnce() -> Vec<PublishedModelAlias>) -> Option<Self> {
        assert!(!FAIL_FLEET.replace(false), "injected fleet failure");
        Some(Self(RoutingSnapshot::of_fleet(Arc::clone(members))))
    }

    fn members(&self) -> &Workers {
        self.0.members()
    }

    fn routing_snapshot(&self) -> Option<&RoutingSnapshot> {
        Some(&self.0)
    }
}

#[test]
fn http_dispatch_retries_failed_model_and_fleet_builds_with_the_installed_registration() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    for atomic in [false, true] {
        for fail_fleet in [false, true] {
            let registry = WorkerRegistry::<Fallible>::new();
            let old = ready_worker("http://retry:1", "m");
            let other = ready_worker("http://survivor:1", "m");
            let id = registry.register(old.clone()).unwrap();
            registry.register(other.clone()).unwrap();
            let retry = crate::settings::RetryConfig {
                max_retries: 7,
                ..Default::default()
            };
            registry.set_model_retry_config("n", retry.clone(), true);
            assert!(registry.refresh_models(&old, vec![ModelCard::new("n")]));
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
            let original = tracked_http_gate(&before.0, &old);
            assert!(original.clone().try_reserve().is_some());
            registry.publish_again();
            let recovered = registry.generation("m");
            let fleet = registry.global_generation();
            let gate = tracked_http_gate(&recovered.0, &new);
            assert!(Arc::ptr_eq(
                gate,
                registry.observe_http_drain(&id).unwrap().gate()
            ));
            assert_eq!(registry.get_retry_config("n"), Some(retry));
            assert!(registry.generation("n").members().is_empty());
            assert!(Arc::ptr_eq(original, tracked_http_gate(&old_fleet.0, &old)));
            assert!(!Arc::ptr_eq(original, gate));
            assert_eq!(original.state(), DrainState::Superseded);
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
fn shadow_policy_refresh_keeps_the_selected_registration_and_its_fence() {
    let registry = WorkerRegistry::<Fallible>::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://shadow:1")
            .model(ModelCard::new("m"))
            .label(crate::labels::SHADOW_LABEL, "trial")
            .build(),
    );
    registry.register(worker.clone()).unwrap();
    let original = registry.shadow_sets("m").unwrap();
    let gate = tracked_http_gate(&original["trial"].0, &worker);
    fence_http(&registry, worker.url());
    registry.publish_shadow_sets_again();
    let updated = registry.shadow_sets("m").unwrap();
    assert!(!Arc::ptr_eq(&original["trial"], &updated["trial"]));
    let current = tracked_http_gate(&updated["trial"].0, &worker);
    assert!(Arc::ptr_eq(gate, current));
    assert!(current.clone().try_reserve().is_none());
}

#[test]
fn failed_detach_publication_cannot_poison_surviving_bindings() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    for (strict, batch_size) in [(false, 1), (true, 1), (false, 2)] {
        let registry = WorkerRegistry::<Fallible>::new();
        let [a, b, c] =
            ["http://a:1", "http://b:1", "http://c:1"].map(|url| ready_worker(url, "m"));
        let id = registry.register(a.clone()).unwrap();
        let survivor = registry.register(b.clone()).unwrap();
        let before = registry.observe_http_drain(&survivor).unwrap();
        let target = registry.observe_http_drain(&id).unwrap();
        if strict {
            registry.fence_registration(target.target()).unwrap();
        }
        let published = registry.generation("m");
        FAIL_MODEL.set(true);
        let failed = catch_unwind(AssertUnwindSafe(|| {
            registry.batch_membership(batch_size, || {
                if strict {
                    registry.remove_registration(target.target())
                } else {
                    registry.remove(&id)
                }
            })
        }));
        assert!(failed.is_err());
        assert!(registry.get(&id).is_none());
        // A second attempt in the batch destructor would already have succeeded
        // for this one-shot failure, or aborted for a repeatable failure.
        assert!(Arc::ptr_eq(&published, &registry.generation("m")));
        registry.publish_again();
        let recovered = registry.generation("m");
        assert!(matches!(recovered.members().as_ref(), [only] if Arc::ptr_eq(only, &b)));
        assert!(Arc::ptr_eq(
            before.gate(),
            tracked_http_gate(&recovered.0, &b)
        ));

        registry.register(c.clone()).unwrap();
        for snapshot in [registry.generation("m"), registry.global_generation()] {
            assert_eq!(snapshot.members().len(), 2);
            for worker in [&b, &c] {
                assert!(tracked_http_gate(&snapshot.0, worker)
                    .clone()
                    .try_reserve()
                    .is_some());
            }
        }
    }
}

#[test]
fn a_tracked_detach_in_a_non_atomic_batch_updates_the_model_before_the_fleet() {
    let registry = WorkerRegistry::<RoutingSnapshot>::new();
    let id = registry.register(ready_worker("http://a:1", "m")).unwrap();
    let b = ready_worker("http://b:1", "m");
    registry.register(b.clone()).unwrap();
    let fleet = registry.global_generation();
    registry.batch_membership(2, || {
        registry.remove(&id).unwrap();
        let model = registry.generation("m");
        assert_eq!(model.members().len(), 1);
        assert!(Arc::ptr_eq(
            tracked_http_gate(&model, &b),
            tracked_http_gate(&fleet, &b)
        ));
        assert!(Arc::ptr_eq(&fleet, &registry.global_generation()));
    });
    assert_eq!(registry.global_generation().members().len(), 1);
}

#[test]
fn http_dispatch_pinned_alias_resolves_the_new_mixed_pool_during_atomic_handoff() {
    use std::{sync::mpsc, thread, time::Duration};

    use crate::test_support::worker_with_model_aliases;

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
    let external = external_worker("http://proxy:1", "n");
    let grpc = grpc_worker("n");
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
    assert_exempt(&pinned, 1);
    assert_eq!(
        tracked_http_gate(&prior, &a).state(),
        DrainState::Superseded
    );
    assert!(Arc::ptr_eq(&pinned, &registry.generation("x")));
    assert!(Arc::ptr_eq(
        tracked_http_gate(&pinned, &new_a),
        tracked_http_gate(&registry.global_generation(), &new_a)
    ));
}
