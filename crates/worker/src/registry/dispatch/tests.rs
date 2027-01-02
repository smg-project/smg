use std::{
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use super::*;
use crate::{
    http_dispatch::{
        HttpDispatch,
        HttpDrainObservationError::{NotFound, Unsupported},
        MissingHttpDispatch,
    },
    identity::basic::Worker,
    registry::{RoutingPool, RoutingSnapshot, WorkerId, WorkerOrigin, WorkerRegistry},
    test_support::{fence_http, ready_worker, BasicWorkerBuilder, Members},
    worker::{
        ConnectionMode, RuntimeType,
        WorkerStatus::{Draining, Failed, Pending, Ready},
        WorkerType,
    },
};

type Registry = WorkerRegistry<RoutingSnapshot>;

#[test]
fn http_dispatch_waits_for_every_poll_or_abandonment_and_every_owner() {
    let gate = DispatchGate::new(1);
    let sent = gate.clone().try_reserve().unwrap();
    let abandoned = gate.clone().try_reserve().unwrap();
    gate.fence();
    assert!(!gate.is_accepting());
    assert!(gate.clone().try_reserve().is_none());
    let permit = sent.first_polled();
    assert_eq!(gate.state(), DrainState::Pending);
    let queued = abandoned.fork();
    drop(abandoned);
    assert_eq!(gate.state(), DrainState::Stopped);
    let delivery = Delivery::from(permit.fork());
    drop(permit);
    drop(delivery);
    assert_eq!(gate.state(), DrainState::Stopped);
    drop(queued);
    assert_eq!(gate.state(), DrainState::Drained);
    assert!(gate.try_reserve().is_none());
}

#[test]
fn http_dispatch_concurrent_fence_cannot_miss_an_admitted_handoff() {
    // Exchange a signal before each race, holding successful reservations
    // across the closer's observation. Bound both sides of the rendezvous.
    let gates: Vec<_> = (1..=512).map(DispatchGate::new).collect();
    let (send, sending) = mpsc::channel();
    let (close, closing) = mpsc::channel();
    let limit = Duration::from_secs(5);
    let (states, handoffs) = thread::scope(|scope| {
        let all = &gates;
        let sender = scope.spawn(move || {
            let mut handoffs = Vec::with_capacity(all.len());
            for gate in all {
                send.send(()).unwrap();
                closing.recv_timeout(limit).unwrap();
                handoffs.push(gate.clone().try_reserve());
            }
            handoffs
        });
        let mut states = Vec::with_capacity(gates.len());
        for (i, gate) in gates.iter().enumerate() {
            close.send(()).unwrap();
            sending.recv_timeout(limit).unwrap();
            if i % 2 == 0 {
                thread::yield_now();
            }
            gate.fence();
            states.push(gate.state());
        }
        (states, sender.join().unwrap())
    });
    for ((gate, at_close), handoff) in gates.iter().zip(states).zip(handoffs) {
        assert_eq!(
            at_close,
            if handoff.is_some() {
                DrainState::Pending
            } else {
                DrainState::Drained
            }
        );
        drop(handoff);
        assert_eq!(gate.state(), DrainState::Drained);
    }
}

fn registered(url: &str) -> (Registry, WorkerId, Arc<dyn Worker>) {
    let registry = Registry::new();
    let worker = ready_worker(url, "m");
    let id = registry.register(worker.clone()).unwrap();
    (registry, id, worker)
}

fn gate(registry: &Registry, id: &WorkerId) -> Arc<DispatchGate> {
    registry.dispatch_for(&registry.get(id).unwrap()).unwrap()
}

fn provider() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("http://external:8000")
            .runtime_type(RuntimeType::External)
            .model(crate::model_card::ModelCard::new("m"))
            .build(),
    )
}

#[test]
fn http_dispatch_missing_binding_invalidates_the_whole_pool_not_the_membership() {
    let (registry, _, tracked) = registered("http://tracked:8000");
    let external = provider();
    registry.register(external.clone()).unwrap();
    let before = registry.generation("m");
    let missing = ready_worker("http://missing:8000", "m");
    // Simulate an index edit without the corresponding live registration.
    registry.add_worker_to_model_index(
        &registry.global_routing_update.lock(),
        "m",
        missing.clone(),
        WorkerOrigin::Local,
    );
    let snapshot = registry.generation("m");
    assert_eq!(snapshot.pool(RoutingPool::HttpRegular).len(), 3);
    for worker in [&tracked, &external, &missing] {
        assert!(matches!(
            snapshot.http_dispatch_for(worker),
            Err(MissingHttpDispatch)
        ));
    }
    assert!(matches!(
        before.http_dispatch_for(&tracked),
        Ok(HttpDispatch::Tracked(_))
    ));
    assert!(matches!(
        before.http_dispatch_for(&external),
        Ok(HttpDispatch::Exempt)
    ));
}

#[test]
fn http_dispatch_only_routed_regular_http_registrations_consume_revisions() {
    let membership = WorkerRegistry::<Members>::new();
    let worker = ready_worker("http://regular:8000", "m");
    let id = membership.register(worker.clone()).unwrap();
    assert_eq!(membership.observe_http_drain(&id).err(), Some(Unsupported));

    let registry = Registry::new();
    for builder in [
        BasicWorkerBuilder::new("grpc://grpc:8000").connection_mode(ConnectionMode::Grpc),
        BasicWorkerBuilder::new("http://prefill:8000").worker_type(WorkerType::Prefill),
        BasicWorkerBuilder::new("http://decode:8000").worker_type(WorkerType::Decode),
        BasicWorkerBuilder::new("http://external:8000").runtime_type(RuntimeType::External),
    ] {
        let id = registry.register(Arc::new(builder.build())).unwrap();
        assert!(registry.dispatch_for(&registry.get(&id).unwrap()).is_none());
        assert_eq!(registry.observe_http_drain(&id).err(), Some(Unsupported));
    }
    let id = registry.register(worker).unwrap();
    assert_eq!(gate(&registry, &id).registration_revision(), 1);
}

#[test]
fn http_dispatch_observation_requires_a_live_local_individually_managed_worker() {
    let registry = Registry::new();
    let url = "http://pending:8000";
    let id = registry.reserve_id_for_url(url);
    assert_eq!(registry.observe_http_drain(&id).err(), Some(Unsupported));
    assert_eq!(
        registry.get_id_by_url_or_reservation(url).as_ref(),
        Some(&id)
    );
    registry.release_reservation(url);
    assert_eq!(registry.observe_http_drain(&id).err(), Some(NotFound));
    registry.on_remote_worker_state(&crate::registry::RemoteWorkerState {
        worker_id: "peer".into(),
        model_id: "m".into(),
        url: "http://peer:8000".into(),
        health: true,
        version: 1,
        spec: vec![],
    });
    let peer = registry.get_id_by_url("http://peer:8000").unwrap();
    let local = [
        BasicWorkerBuilder::new("http://rank:8000").dp_config(0, 2),
        BasicWorkerBuilder::new("http://ws:8000").label("realtime", "true"),
        BasicWorkerBuilder::new("http://found:8000")
            .label(crate::labels::DISCOVERY_PROVIDER_LABEL, ""),
    ];
    for id in
        std::iter::once(peer).chain(local.map(|b| registry.register(Arc::new(b.build())).unwrap()))
    {
        assert_eq!(registry.observe_http_drain(&id).err(), Some(Unsupported));
        let selected = gate(&registry, &id);
        assert!(selected.clone().try_reserve().is_some());
        fence_http(&registry, registry.get(&id).unwrap().url());
        assert!(selected.try_reserve().is_none());
    }
}

#[test]
fn http_dispatch_observation_does_not_mistake_a_departing_row_for_a_reservation() {
    let registry = Registry::new();
    let id = registry
        .register(ready_worker("http://leaving:8000", "m"))
        .unwrap();
    let (left, resume) = registry.arm_after_worker_leave_pause();
    thread::scope(|scope| {
        let removal = scope.spawn(|| registry.remove(&id));
        left.recv_timeout(Duration::from_secs(5)).unwrap();
        let observation = scope.spawn(|| registry.observe_http_drain(&id));
        let deadline = Instant::now() + Duration::from_secs(5);
        while registry.mutation_lock_strong_count(&id) < 3 && !observation.is_finished() {
            assert!(
                Instant::now() < deadline,
                "observer never reached the ID lock"
            );
            thread::yield_now();
        }
        resume.send(()).unwrap();
        assert!(removal.join().unwrap().is_some());
        assert_eq!(observation.join().unwrap().err(), Some(NotFound));
    });
}

#[test]
fn http_dispatch_ordinary_drain_recovery_and_departure_never_fence_a_selection() {
    let (registry, id, worker) = registered("http://ordinary:8000");
    let first = gate(&registry, &id);
    registry.transition_status(&id, Draining).unwrap();
    assert!(first.clone().try_reserve().is_some());
    assert!(!registry.replace_claiming_local_unless_draining(
        &id,
        ready_worker(worker.url(), "m"),
        worker.revision()
    ));
    registry.register_or_replace_clearing_drain(worker.clone());
    assert_eq!(worker.status(), Pending);
    assert!(Arc::ptr_eq(&first, &gate(&registry, &id)));
    registry.transition_status(&id, Ready).unwrap();
    assert_eq!(first.state(), DrainState::Pending);
    registry.remove(&id).unwrap();
    assert_eq!(first.state(), DrainState::Superseded);
    assert!(first.is_accepting());
    drop(first.clone().try_reserve().unwrap().first_polled());
    assert_eq!(first.state(), DrainState::Superseded);
}

#[test]
fn http_dispatch_exact_fence_survives_refresh_revive_and_detach() {
    let (registry, id, worker) = registered("http://strict:8000");
    let observed = registry.observe_http_drain(&id).unwrap();
    let selected = observed.gate();
    let held = selected.clone().try_reserve().unwrap();
    worker.raise_revision_to(100);
    registry.register_or_replace(worker.clone());
    assert!(!registry.replace(&id, ready_worker("http://other:8000", "m")));
    assert!(!registry.replace_claiming_local(&id, ready_worker(worker.url(), "m"), 99));
    assert!(!registry.http_registration_fenced(&id));
    registry.transition_status(&id, Draining).unwrap();
    let mut events = registry.subscribe_events();
    let (_, prior) = registry.fence_registration(observed.target()).unwrap();
    assert_eq!(prior, Draining);
    assert_eq!(selected.state(), DrainState::Pending);
    assert!(registry.http_registration_fenced(&id));
    assert_eq!(registry.transition_status(&id, Ready), None);
    assert!(!registry.replace_claiming_local(
        &id,
        ready_worker(worker.url(), "m"),
        worker.revision()
    ));
    assert!(events.try_recv().is_err());
    assert_eq!(
        registry.register_or_replace_clearing_drain(worker.clone()),
        id
    );
    assert_eq!(
        registry.register_or_replace_starting_anew(worker.clone(), true),
        id
    );
    assert_eq!(worker.status(), Draining);
    assert!(Arc::ptr_eq(selected, &gate(&registry, &id)));
    registry.remove_registration(observed.target()).unwrap();
    assert!(selected.clone().try_reserve().is_none());
    drop(held);
    assert_eq!(selected.state(), DrainState::Drained);
}

#[test]
fn http_dispatch_only_a_fence_before_replacement_can_prove_drain() {
    for fence_first in [false, true] {
        let (registry, id, worker) = registered("http://replace:8000");
        let old = registry.observe_http_drain(&id).unwrap();
        let held = old.gate().clone().try_reserve().unwrap().first_polled();
        if fence_first {
            registry.fence_registration(old.target()).unwrap();
        } else {
            registry.transition_status(&id, Draining).unwrap();
        }
        let next = ready_worker(worker.url(), "m");
        assert!(registry.replace(&id, next.clone()));
        // An exact removal cannot finish a successor's drain. An ordinary
        // replacement still inherits Draining.
        assert_eq!(next.status(), if fence_first { Ready } else { Draining });
        assert!(registry.current_registration(old.target()).is_none());
        assert!(registry.fence_registration(old.target()).is_none());
        assert!(registry.remove_registration(old.target()).is_none());
        assert!(Arc::ptr_eq(&registry.get(&id).unwrap(), &next));
        assert_eq!(old.gate().clone().try_reserve().is_none(), fence_first);
        let current = gate(&registry, &id);
        let work = current.clone().try_reserve().unwrap().first_polled();
        assert_eq!(
            old.gate().state(),
            if fence_first {
                DrainState::Stopped
            } else {
                DrainState::Superseded
            }
        );
        drop(held);
        assert_eq!(
            old.gate().state(),
            if fence_first {
                DrainState::Drained
            } else {
                DrainState::Superseded
            }
        );
        assert_eq!(current.state(), DrainState::Pending);
        drop(work);
    }
}

#[test]
fn http_dispatch_exact_fence_stops_a_deferred_ready_promotion() {
    let (registry, id, worker) = registered("http://deferred:8000");
    registry.transition_status(&id, Failed).unwrap();
    let successor = ready_worker(worker.url(), "new");
    registry.batch_membership_atomic(2, || {
        assert_eq!(
            registry.register_or_replace_clearing_drain(successor.clone()),
            id
        );
        assert_eq!(successor.status(), Failed);
        fence_http(&registry, successor.url());
    });
    assert_eq!(successor.status(), Draining);
    assert!(gate(&registry, &id).try_reserve().is_none());
}

#[test]
fn in_place_refresh_and_restart_have_the_same_revision_rules_across_transports() {
    for mode in [
        ConnectionMode::Http,
        ConnectionMode::Grpc,
        ConnectionMode::Zmq,
    ] {
        let registry = Registry::new();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://refresh:8000")
                .connection_mode(mode)
                .status(Ready)
                .build(),
        );
        let id = registry.register(worker.clone()).unwrap();
        let revision = worker.revision();
        assert_eq!(registry.register_or_replace(worker.clone()), id);
        assert_eq!(worker.revision(), revision);
        registry.transition_status(&id, Draining).unwrap();
        for (clear, expected) in [
            (false, (Draining, revision)),
            (true, (Pending, revision + 1)),
        ] {
            assert_eq!(
                registry.register_or_replace_starting_anew(worker.clone(), clear),
                id
            );
            assert_eq!((worker.status(), worker.revision()), expected, "{mode:?}");
        }
    }
}

#[test]
fn same_url_replacement_tracks_only_the_current_regular_http_role() {
    let url = "http://reclassified:8000";
    let (registry, id, _) = registered(url);
    for builder in [
        BasicWorkerBuilder::new(url).connection_mode(ConnectionMode::Grpc),
        BasicWorkerBuilder::new(url).worker_type(WorkerType::Decode),
        BasicWorkerBuilder::new(url).worker_type(WorkerType::Prefill),
        BasicWorkerBuilder::new(url).runtime_type(RuntimeType::External),
    ] {
        let old = gate(&registry, &id);
        assert!(registry.replace(&id, Arc::new(builder.build())));
        assert_eq!(old.state(), DrainState::Superseded);
        assert_eq!(registry.observe_http_drain(&id).err(), Some(Unsupported));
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
fn untracked_replacements_publish_ready_without_waiting_for_an_unrelated_lock() {
    let (registry, other, _) = registered("http://other:8000");
    let lock = registry.mutation_lock_for(&other);
    let _held = lock.lock();
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://grpc:8000")
            .connection_mode(ConnectionMode::Grpc)
            .status(Failed)
            .build(),
    );
    let id = registry.register(first.clone()).unwrap();
    let next: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::carrying(&first).status(Ready).build());
    assert_eq!(
        registry.register_or_replace_clearing_drain(next.clone()),
        id
    );
    assert_eq!(next.status(), Ready);
}

#[test]
fn http_dispatch_exempt_outcomes_follow_the_handle_not_the_url() {
    let registry = Registry::new();
    let worker = provider();
    let id = registry.register(worker.clone()).unwrap();
    let record = || registry.with_current_http_dispatch(&worker, &HttpDispatch::Exempt, || ());
    assert!(record().is_some());
    assert!(registry.replace(&id, provider()));
    assert!(!registry.is_current_http_dispatch(&worker, &HttpDispatch::Exempt));
    assert!(record().is_none());
}

#[test]
fn http_dispatch_same_arc_rejoin_and_separate_registries_are_independent() {
    let (registry, id, worker) = registered("http://rejoin:8000");
    let other = Registry::new();
    let other_id = other.register(worker.clone()).unwrap();
    let observed = registry.observe_http_drain(&id).unwrap();
    let first = observed.gate();
    let old = HttpDispatch::Tracked(first.clone());
    let foreign = gate(&other, &other_id);
    assert_eq!(
        first.registration_revision(),
        foreign.registration_revision()
    );
    assert!(!other.is_current_http_dispatch(&worker, &old));
    let mut wrong = observed.target().clone();
    wrong.registry_instance_id = other.http_dispatch_instance_id();
    assert!(registry.fence_registration(&wrong).is_none());
    registry.fence_registration(observed.target()).unwrap();
    registry.remove_registration(observed.target()).unwrap();
    worker.set_status(Ready);
    let new_id = registry.register(worker.clone()).unwrap();
    let next = gate(&registry, &new_id);
    assert_ne!(first.registration_revision(), next.registration_revision());
    assert!(registry
        .with_current_http_dispatch(&worker, &old, || panic!("stale write"))
        .is_none());
    assert!(registry.is_current_http_dispatch(&worker, &HttpDispatch::Tracked(next.clone())));
    assert!(first.clone().try_reserve().is_none());
    assert!(next.try_reserve().is_some());
    assert!(foreign.try_reserve().is_some());
}

#[test]
fn http_dispatch_a_retained_gate_does_not_retain_the_worker() {
    for receipt_first in [false, true] {
        let (registry, id, worker) = registered("http://retired:8000");
        let weak = Arc::downgrade(&worker);
        let receipt = registry.observe_http_drain(&id).unwrap();
        let weak_gate = Arc::downgrade(receipt.gate());
        let work = receipt.gate().clone().try_reserve().unwrap().first_polled();
        registry.fence_registration(receipt.target()).unwrap();
        registry.remove_registration(receipt.target()).unwrap();
        drop(worker);
        assert!(weak.upgrade().is_none());
        assert_eq!(receipt.gate().state(), DrainState::Stopped);
        if receipt_first {
            drop(receipt);
            assert!(weak_gate.upgrade().is_some());
            drop(work);
        } else {
            drop(work);
            assert_eq!(receipt.gate().state(), DrainState::Drained);
            drop(receipt);
        }
        assert!(weak_gate.upgrade().is_none());
    }
}
