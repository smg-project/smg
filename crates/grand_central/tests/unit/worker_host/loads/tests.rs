use std::{slice, time::Instant};

use smg_worker::{
    common_proto::EngineLoad, health::overload::OverloadThresholds, registry::WorkerRegistry,
    worker::WorkerLoadResponse,
};

use super::*;
use crate::{
    engine::view::{WireModes, WorkerId},
    store::{GatewayId, MemoryStore, Overload, Reachability, Registrant, WorkerFacts},
    worker_host::Members,
};

mod lives;

const URL: &str = "http://loads:8000";
const MODEL: &str = "m";
const PERIOD: Duration = Duration::from_secs(2);

struct Replica {
    objects: Arc<Objects<Members>>,
    store: MemoryStore,
}

impl Replica {
    fn new() -> Self {
        Self {
            objects: Arc::new(Objects::new(Arc::new(WorkerRegistry::new()))),
            store: MemoryStore::new(),
        }
    }

    /// The holder's object is ready on return.
    fn add(&self, facts: WorkerFacts) -> (WorkerId, Arc<dyn Worker>) {
        let written = self.objects.upsert(&self.store, facts, Registrant::Control);
        let id = written.expect("the store takes the write").id();
        let stored = self.objects.read_row(id).expect("the registered record");
        self.objects.connect_row(&self.store, id, stored.revision);
        let registry = self.objects.registry();
        let object = registry.get_by_url(&stored.facts.key);
        (id, object.expect("an object"))
    }
}

fn facts(url: &str) -> WorkerFacts {
    WorkerFacts {
        key: url.to_string(),
        engine: url.to_string(),
        incarnation: 1,
        models: vec![MODEL.to_string()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        ..Default::default()
    }
}

/// With `host_local_unchecked`, the monitor skips loads for rows only one gateway can reach.
#[test]
fn a_hosts_load_monitor_asks_no_worker_its_host_cannot_dial() {
    const LOCAL: &str = "http://loads-local:8000";
    const STRANGER: &str = "http://loads-stranger:8000";
    let local = |url: &str| WorkerFacts {
        reachable_from: Reachability::Gateway(GatewayId(1)),
        ..facts(url)
    };
    let mut replica = Replica::new();
    replica.objects =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_host_local_unchecked());
    let (_, reached) = replica.add(facts(URL));
    let (_, unreached) = replica.add(local(LOCAL));
    let monitor = load_monitor(&replica.objects, PERIOD);
    assert!(monitor.loads_wanted(slice::from_ref(&reached)));
    assert!(!monitor.loads_wanted(slice::from_ref(&unreached)));

    // The default allows all workers. Even with checks off, an unknown URL remains eligible.
    let checking = Replica::new();
    let (_, stranger) = checking.add(local(STRANGER));
    let dialed = load_monitor(&checking.objects, PERIOD);
    assert!(dialed.loads_wanted(slice::from_ref(&stranger)));
    assert!(monitor.loads_wanted(slice::from_ref(&stranger)));
}

/// Below the worker crate's 100 ms floor, including zero, the interval defaults to one second.
#[test]
fn a_hosts_load_monitor_polls_at_the_interval_its_host_states() {
    let replica = Replica::new();
    let polled = |every: Duration| load_monitor(&replica.objects, every).interval();
    for stated in [100, 250, 1_000, 2_000, 2_500] {
        let stated = Duration::from_millis(stated);
        assert_eq!(polled(stated), stated, "{stated:?}");
    }
    for short in [0, 1, 99] {
        let short = Duration::from_millis(short);
        assert_eq!(polled(short), Duration::from_secs(1), "{short:?}");
    }
}

/// Pushes and polls use the object's thresholds. Here 0.8 token usage meets the 0.8 limit.
#[tokio::test]
async fn a_hosts_load_monitor_judges_by_the_objects_thresholds_and_publishes_its_reports() {
    const OTHER: &str = "http://loads-b:8000";
    let mut replica = Replica::new();
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    replica.objects =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(defaults));
    let (_, strict) = replica.add(WorkerFacts {
        overload: Overload {
            waiting_requests: Some(2),
            ..Default::default()
        },
        ..facts(URL)
    });
    let (_, plain) = replica.add(facts(OTHER));
    let monitor = load_monitor(&replica.objects, PERIOD);
    let published = monitor.subscribe();
    let period = format!("default_interval: {PERIOD:?}");
    assert!(format!("{monitor:?}").contains(&period), "{monitor:?}");
    // Even a host with no thresholds wants loads from workers without thresholds.
    let bare = Replica::new();
    let (_, unjudged) = bare.add(facts(URL));
    let unjudging = load_monitor(&bare.objects, PERIOD);
    assert!(unjudging.loads_wanted(slice::from_ref(&unjudged)));

    let waiting = |waiting_requests| EngineLoad {
        waiting_requests,
        ..Default::default()
    };
    let now = Instant::now();
    // The first row overrides the host's queue limit, while the second inherits it.
    monitor.apply_pushed_load(&strict, 0, &waiting(3), now);
    monitor.apply_pushed_load(&plain, 0, &waiting(3), now);
    assert!(strict.is_overloaded());
    assert!(!plain.is_overloaded());
    monitor.apply_pushed_load(&plain, 0, &waiting(9), now);
    assert!(plain.is_overloaded());
    let used = |token_usage| EngineLoad {
        token_usage,
        ..Default::default()
    };
    monitor.apply_pushed_load(&strict, 0, &used(0.79), now);
    assert!(!strict.is_overloaded());
    monitor.apply_pushed_load(&strict, 0, &used(0.8), now);
    assert!(strict.is_overloaded());
    monitor.apply_pushed_load(&strict, 0, &waiting(3), now);

    monitor.flush_pushed_for_test();
    let waits = |url| {
        let snapshot = published.borrow();
        snapshot
            .get(url)
            .map(WorkerLoadResponse::total_waiting_reqs)
    };
    assert_eq!((waits(URL), waits(OTHER)), (Some(3), Some(9)));

    // Readers keep the last snapshot on drop. Verdicts stay until the host clears them or
    // another monitor starts its event loop.
    drop(monitor);
    assert!(strict.is_overloaded() && plain.is_overloaded());
    assert_eq!((waits(URL), waits(OTHER)), (Some(3), Some(9)));

    let next = load_monitor(&replica.objects, PERIOD);
    let again = next.subscribe();
    let empty = |url| again.borrow().get(url).is_none();
    assert!(empty(URL) && empty(OTHER));
    next.start_event_loop();
    assert!(!strict.is_overloaded() && !plain.is_overloaded());
    next.apply_pushed_load(&plain, 0, &waiting(9), now);
    drop(next);
    assert!(plain.is_overloaded());
    let registry = replica.objects.registry();
    assert_eq!(registry.clear_all_overload_flags(), 1);
    assert!(!plain.is_overloaded());
}
