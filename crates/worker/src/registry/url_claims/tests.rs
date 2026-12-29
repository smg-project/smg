use std::{sync::mpsc, thread, time::Duration};

use futures::FutureExt;

use super::*;
use crate::{registry::RoutingSnapshot, test_support::ready_worker};

type Registry = WorkerRegistry<RoutingSnapshot>;
const LIMIT: Duration = Duration::from_secs(5);

fn coordinated_registry() -> Registry {
    let registry = Registry::new();
    registry.enable_url_cleanup(LIMIT);
    registry
}

// The predicate holds the fleet mutex. A guard cannot release its claim until
// the waiter atomically unlocks and parks. Observing it never wakes it.
pub(super) fn note_contention<G: Generation>(registry: &WorkerRegistry<G>, blocked: bool) {
    if blocked {
        if let Some(signal) = registry.transition_test_hooks.lock().on_url_wait.take() {
            let _ = signal.send(());
        }
    }
}

fn while_blocked<T: Send + 'static>(
    registry: &Arc<Registry>,
    wait: impl FnOnce(&Registry) -> T + Send + 'static,
    release: impl FnOnce(),
) -> T {
    let (signal, blocked) = mpsc::channel();
    registry.transition_test_hooks.lock().on_url_wait = Some(signal);
    let (done, result) = mpsc::channel();
    // Own the registry so a failed deadline cannot hang a scoped auto-join.
    let waiter = thread::spawn({
        let registry = Arc::clone(registry);
        move || {
            let _ = done.send(wait(&registry));
        }
    });
    let reached = blocked.recv_timeout(LIMIT);
    release();
    let answer = result
        .recv_timeout(LIMIT)
        .inspect_err(|_| {
            // Rescue a stranded thread only after the test has already failed.
            registry.url_cleaned.notify_all();
        })
        .expect("the final claim release must wake the waiter");
    waiter.join().unwrap();
    reached.expect("the operation must wait for the URL claim");
    answer
}

#[test]
fn http_dispatch_cleanup_excludes_only_a_rejoin_at_the_claimed_url() {
    let registry = Arc::new(coordinated_registry());
    let url = "http://rejoining:8000";
    let claim = registry.claim_url_cleanup(url).unwrap();
    let id = while_blocked(
        &registry,
        move |registry| registry.register(ready_worker(url, "m")).unwrap(),
        || {
            let other = registry
                .register(ready_worker("http://other:8000", "m"))
                .unwrap();
            assert!(registry.get(&other).is_some());
            assert!(registry.get_by_url(url).is_none());
            drop(claim);
        },
    );
    assert_eq!(registry.get_id_by_url(url), Some(id));
    assert!(registry.claim_url_cleanup(url).is_none());
}

#[cfg(feature = "workflow")]
#[test]
fn http_dispatch_rank_retry_drops_its_provisional_id_before_waiting() {
    use crate::{identity::builder::rank_url, test_support::connected_zmq_group};

    let registry = Arc::new(coordinated_registry());
    let group = connected_zmq_group("ipc:///tmp/decodes", 2);
    let id = registry.register(group.clone()).unwrap();
    let url = rank_url(group.url(), 1);
    let claim = registry.claim_url_cleanup(&url).unwrap();
    let ranks = while_blocked(
        &registry,
        move |registry| registry.expand_connected_zmq_ranks(&id, group.revision(), &group),
        || {
            assert!(registry.get_id_by_url_or_reservation(&url).is_none());
            drop(claim);
        },
    )
    .expect("the rank's provisional ID must not conflict with its own retry");
    assert_eq!(registry.get_id_by_url(&url).as_ref(), Some(&ranks[1].0));
}

#[test]
fn cleanup_waits_for_publication_then_spares_the_new_worker() {
    let registry = Arc::new(coordinated_registry());
    let url = "http://publisher:8000";
    let workers = [ready_worker(url, "m")];
    let publication = registry
        .claim_registration_batch(&workers)
        .now_or_never()
        .unwrap();
    let claimed = while_blocked(
        &registry,
        move |registry| registry.claim_url_cleanup(url).is_some(),
        || {
            registry.register(Arc::clone(&workers[0])).unwrap();
            drop(publication);
        },
    );
    assert!(!claimed, "a published successor must not be evicted");
}

#[test]
fn cleanup_waits_for_the_last_overlapping_publisher_even_when_neither_commits() {
    let registry = Arc::new(coordinated_registry());
    let url = "http://overlap:8000";
    let first = [ready_worker(url, "first")];
    let second = [ready_worker(url, "second")];
    let a = registry
        .claim_registration_batch(&first)
        .now_or_never()
        .unwrap();
    let b = registry
        .claim_registration_batch(&second)
        .now_or_never()
        .unwrap();
    drop(a);
    let claimed = while_blocked(
        &registry,
        move |registry| registry.claim_url_cleanup(url).is_some(),
        || drop(b),
    );
    assert!(claimed, "the URL is vacant after both publishers abandon");
}

#[test]
fn a_cleanup_wakes_every_publisher_of_its_url_and_no_others() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Wake, Waker},
    };

    struct Signal(mpsc::Sender<()>);
    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.0.send(()).unwrap();
        }
    }

    let registry = coordinated_registry();
    let workers = [ready_worker("http://waiting:8000", "m")];
    let claim = registry.claim_url_cleanup(workers[0].url()).unwrap();
    let other = registry.claim_url_cleanup("http://other:8000").unwrap();
    let (tx, wakes) = mpsc::channel();
    let waker = Waker::from(Arc::new(Signal(tx)));
    let mut cx = Context::from_waker(&waker);
    let mut first = pin!(registry.claim_registration_batch(&workers));
    let mut second = pin!(registry.claim_registration_batch(&workers));
    assert!(first.as_mut().poll(&mut cx).is_pending());
    assert!(second.as_mut().poll(&mut cx).is_pending());
    drop(other);
    assert!(wakes.try_recv().is_err());
    drop(claim);
    assert_eq!(wakes.try_iter().count(), 2);
    assert!(first.poll(&mut cx).is_ready());
    assert!(second.poll(&mut cx).is_ready());
}

#[test]
fn duplicate_urls_balance_and_a_blocked_tail_takes_no_partial_claims() {
    let registry = coordinated_registry();
    let a = "http://a:8000";
    let b = "http://b:8000";
    let batch = [
        ready_worker(a, "first"),
        ready_worker(a, "second"),
        ready_worker(b, "third"),
    ];
    let all = registry
        .claim_registration_batch(&batch)
        .now_or_never()
        .unwrap();
    let one = registry
        .claim_registration_batch(&batch[..1])
        .now_or_never()
        .unwrap();
    {
        let update = registry.global_routing_update.lock();
        assert!(matches!(
            update.url_activity.get(a),
            Some(UrlActivity::Publishing(3))
        ));
        assert!(matches!(
            update.url_activity.get(b),
            Some(UrlActivity::Publishing(1))
        ));
    }
    drop(all);
    {
        let update = registry.global_routing_update.lock();
        assert!(matches!(
            update.url_activity.get(a),
            Some(UrlActivity::Publishing(1))
        ));
        assert!(!update.url_activity.contains_key(b));
    }
    let cleanup = registry.claim_url_cleanup(b).unwrap();
    assert!(registry
        .claim_registration_batch(&batch)
        .now_or_never()
        .is_none());
    drop(one);
    {
        let update = registry.global_routing_update.lock();
        assert!(
            !update.url_activity.contains_key(a),
            "the rejected batch must not retain A"
        );
        assert!(update.cleaning_url(b));
    }
    drop(cleanup);
    assert!(registry
        .global_routing_update
        .lock()
        .url_activity
        .is_empty());
}
