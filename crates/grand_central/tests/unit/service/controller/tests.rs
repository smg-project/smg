use std::{
    fs::File,
    future::pending,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc as sync_mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use axum::serve::Listener as _;
use tokio::{
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot, watch},
    task::JoinSet,
    time::timeout,
};
use tonic::{
    codegen::tokio_stream::{wrappers::ReceiverStream, Stream, StreamExt as _},
    transport::{server::TcpIncoming, Server},
};

use super::{
    config::tests::valid,
    decide,
    decision_slots::{tests as bed, TERM_MARK},
    following,
    principal::{tests::told, Layer},
    readiness::{
        tests::{detached, fenced},
        Phase, State,
    },
    replication::{
        election::{self, ElectionObservation},
        standby::{Lag, Lapse},
    },
    tell_readiness, tell_role, unnamed_port, Bound, ConfigError, Controller, Error, NoFollow,
    Scope, Service, Tls,
};
use crate::{
    service::{
        elector::{
            ConditionalWriteOutcome, ElectError, ElectionSettings, Elector, LeaseBackend,
            LeaseRecord, MemoryLease, TickOutcome,
        },
        proto::{self, busy::Reason, grand_central_server::GrandCentral as _},
    },
    store::{HealthPolicy, Registrant, WorkerFacts, WorkerStatus},
    tests::shutdown,
};

mod h2_windows;
#[cfg(feature = "follower")]
mod silent_gateways;

impl Controller {
    async fn serve_until(
        self,
        shutdown: impl std::future::Future<Output = ()>,
        fault: impl std::future::Future<Output = Error>,
    ) -> Result<(), Error> {
        let warm = super::warm_up::executable(self.config.controller_id.clone());
        Box::pin(self.serve_with(shutdown, fault, warm)).await
    }
}

struct GivesWay {
    lease: MemoryLease,
    writes: u32,
}

impl LeaseBackend for GivesWay {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        assert!(self.writes > 0, "the lease gave way");
        self.writes -= 1;
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[tokio::test]
async fn every_accepted_socket_sends_at_once() {
    let plain = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = plain.local_addr().expect("its address");
    let dialed = TcpStream::connect(addr).await.expect("a connection");
    let (socket, _) = plain.accept().await.expect("accepted");
    assert!(
        !socket.nodelay().expect("the option reads"),
        "the kernel's default holds small writes"
    );
    drop(dialed);

    let mut controller = Controller::bind(valid()).await.expect("the listeners bind");
    assert!(!controller.listeners.is_empty());
    for bound in &mut controller.listeners {
        let dialed = TcpStream::connect(bound.addr).await.expect("a connection");
        let socket = bound
            .listener
            .next()
            .await
            .expect("a socket")
            .expect("accepted");
        assert!(
            socket.nodelay().expect("the option reads"),
            "{}",
            bound.name
        );
        drop(dialed);
    }
    let dialed = TcpStream::connect(controller.admin_addr)
        .await
        .expect("a connection");
    let (socket, _) = controller.admin.accept().await;
    assert!(socket.nodelay().expect("the option reads"), "admin");
    drop(dialed);
}

#[tokio::test]
async fn the_controller_starts_the_deciding_threads_its_configuration_counts() {
    let mut config = valid();
    config.decide_shards = 3;
    let controller = Controller::bind(config).await.expect("the listeners bind");
    let deciders = &controller.shared.deciders;
    let highest = (0..64)
        .map(|index| deciders.of(&format!("model-{index}")))
        .max();
    assert_eq!(highest, Some(2));
}

#[tokio::test]
async fn the_bind_draws_its_logs_first_place() {
    let mut starts = Vec::new();
    for _ in 0..2 {
        let controller = Controller::bind(valid()).await.expect("the listeners bind");
        starts.push(controller.readiness.log_head());
    }
    assert_ne!(starts[0].seq, starts[1].seq, "two runs start apart");
    assert!(starts.iter().all(|start| start.seq != 0 && start.term == 0));
}

#[tokio::test]
async fn the_bind_takes_its_handles_of_one_journal() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let store = controller.store();
    let drawn = controller.readiness.log_head();
    let written = WorkerFacts {
        key: "http://w:8000".to_owned(),
        ..WorkerFacts::default()
    };
    store.upsert(written);
    let head = controller.readiness.log_head();
    assert_ne!(head, drawn, "the write moved the readiness's log");
    assert_eq!(controller.shared.follower().place(), head);
    crate::store::MemoryStore::set_term(&store, 1);
    assert_eq!(controller.shared.store_term(), 1);
}

#[tokio::test]
async fn a_controller_hands_out_the_fence_its_bind_took() {
    let mut controller = Controller::bind(valid()).await.expect("the listeners bind");
    let bound = controller.fence();
    controller.elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the settings are in order");
    assert!(Arc::ptr_eq(&controller.fence(), &bound));
    assert!(!Arc::ptr_eq(&controller.elector.fence(), &bound));
}

#[tokio::test]
async fn a_controller_hands_its_candidate_the_sync_its_lag_reads() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let now = Instant::now();
    assert_eq!(controller.elector.reads_unsynced(now), Some(None));
}

#[tokio::test]
async fn a_serve_whose_election_thread_is_gone_ends_with_an_error() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(300),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(200),
    };
    for writes in [0, 1] {
        let mut controller = Controller::bind(valid()).await.expect("the listeners bind");
        controller.elector = Elector::new(
            Box::new(GivesWay {
                lease: MemoryLease::new(),
                writes,
            }),
            "controller-0@127.0.0.1:1",
            settings,
        )
        .expect("the settings are in order");
        let served = timeout(Duration::from_secs(10), controller.serve(pending()))
            .await
            .expect("the serve ends within ten seconds");
        assert!(
            matches!(served, Err(Error::ElectionEnded)),
            "a lease that gave way after {writes} writes: {served:?}"
        );
    }
}

struct Away;

impl LeaseBackend for Away {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        Err(ElectError::Io {
            place: self.place(),
            source: std::io::Error::other("the store is away"),
        })
    }

    fn write(
        &mut self,
        _expected: Option<&LeaseRecord>,
        _record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        self.read().map(|_| ConditionalWriteOutcome::Moved)
    }

    fn place(&self) -> String {
        "a store that is away".to_owned()
    }
}

#[tokio::test]
async fn a_served_controller_counts_the_election_steps_its_lease_store_fails() {
    use super::{decision_slots::DecideStats, metrics::LoadTotals};
    use crate::store::StoreStats;

    let settings = ElectionSettings {
        duration: Duration::from_millis(300),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(200),
    };
    let mut controller = Controller::bind(valid()).await.expect("the listeners bind");
    controller.elector = Elector::new(Box::new(Away), "controller-0@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let metrics = Arc::clone(&controller.metrics);
    let failed = |kind: &str| {
        let scrape = metrics.render(
            || State::Starting,
            &LoadTotals::default(),
            &DecideStats::default(),
            StoreStats::default,
        );
        let series = format!("smg_grand_central_election_step_failures_total{{kind=\"{kind}\"}} ");
        let line = scrape.lines().find(|line| line.starts_with(&series))?;
        line.rsplit(' ').next()?.parse::<u64>().ok()
    };
    assert_eq!(failed("take"), Some(0), "the series stands before a step");
    let serve = controller.serve(async {
        while failed("take") < Some(3) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    timeout(Duration::from_secs(20), serve)
        .await
        .expect("three looks fail within twenty seconds")
        .expect("a clean stop");
    assert_eq!(
        (failed("renew"), failed("renew_late")),
        (Some(0), Some(0)),
        "a replica that never held the lease renewed nothing"
    );
}

#[tokio::test]
async fn overlapping_lone_binds_issue_distinct_first_leases() {
    use std::{sync::atomic::AtomicU64, time::UNIX_EPOCH};

    use crate::service::elector::TERMS_FROM;

    let directory = tempfile::tempdir().expect("a spec directory");
    let file = directory.path().join("policy.yaml");
    std::fs::write(
        &file,
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    pick: random\n",
    )
    .expect("the spec file");
    let (first, second) = tokio::join!(Controller::bind(valid()), Controller::bind(valid()));
    let mut ids = Vec::new();
    for (bound, serving_second) in [(first, 41), (second, 42)] {
        let mut controller = bound.expect("bind");
        let clock = AtomicU64::new(serving_second);
        controller
            .elector
            .starts_at(40, move || {
                UNIX_EPOCH + TERMS_FROM + Duration::from_secs(clock.fetch_add(1, Ordering::Relaxed))
            })
            .expect("both bound in second 40");
        controller.spec_file(&file).await.expect("spec file");
        let mut readiness = controller.readiness();
        let shared = Arc::clone(&controller.shared);
        let store = controller.store();
        let workers = controller.workers();
        let serve = controller.serve(async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            bed::fleet(&store, &workers);
            store.apply(bed::preset("random", 2)).expect("a policy");
            let (send, mut answers) = mpsc::channel(16);
            let issued = bed::burst(&shared.deciders, &send, &mut answers).await;
            ids.push(issued.into_iter().flatten().min().expect("a lease"));
        });
        timeout(Duration::from_secs(20), serve)
            .await
            .expect("the serve ends")
            .expect("a clean stop");
    }
    assert_eq!(ids, [(41_u64 << 32) | 1, (42_u64 << 32) | 1]);
}

#[tokio::test]
async fn a_served_controller_decides_under_its_next_term_past_a_terms_mark() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let (shared, store) = (Arc::clone(&controller.shared), controller.store());
    let workers = controller.workers();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        let (wait, begun) = (Duration::from_secs(20), Instant::now());
        let first = loop {
            if let Some(term) = shared.leading(Instant::now()) {
                break term;
            }
            assert!(begun.elapsed() < wait, "no first take");
            tokio::time::sleep(Duration::from_millis(5)).await;
        };
        bed::fleet(&store, &workers);
        let applied = store.apply(bed::preset("random", 1));
        applied.expect("above the unbound start");
        store.spend_ids(u32::MAX - TERM_MARK + 4);
        let (sender, mut answers) = mpsc::channel(64);
        let mut terms = Vec::new();
        while !terms.contains(&(first + 1)) {
            assert!(begun.elapsed() < wait, "no pick under the next term");
            let read = bed::burst(&shared.deciders, &sender, &mut answers).await;
            terms.extend(read.into_iter().flatten().map(|id| id >> 32));
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        terms.dedup();
        assert_eq!(
            terms,
            [first, first + 1],
            "the term of the mark, then the next"
        );
        stop.send(()).expect("the serve waits for its stop");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends at its stop");
    served.expect("a serve that leaves by its signal");
}

#[tokio::test]
async fn a_served_controller_keeps_no_sent_prefixes_of_a_model_whose_workers_left() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let (shared, store) = (Arc::clone(&controller.shared), controller.store());
    let workers = controller.workers();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        let (wait, begun) = (Duration::from_secs(20), Instant::now());
        while shared.leading(Instant::now()).is_none() {
            assert!(begun.elapsed() < wait, "no first take");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let (singles, sides) = bed::fleet(&store, &workers);
        let applied = store.apply(bed::keyed_cache_aware(1));
        applied.expect("above the unbound start");
        let records = || store.deciding(|world| world.front().affinity().held());
        let (sender, mut answers) = mpsc::channel(64);
        let read = bed::burst_of(&shared.deciders, &sender, &mut answers, bed::hashed).await;
        assert!(read.iter().any(Result::is_ok), "no pick: {read:?}");
        let sent = records();
        assert!(
            matches!(sent.as_slice(), [(_, workers)] if !workers.is_empty()),
            "one model's record, of the workers its picks named: {sent:?}"
        );
        for id in singles.into_iter().chain(sides.map(|(_, id)| id)) {
            let revision = workers.read_row(id).expect("the row").revision;
            workers.remove(&store, id, revision).expect("a removal");
        }
        while !records().is_empty() {
            assert!(begun.elapsed() < wait, "a record no worker is left in");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        stop.send(()).expect("the serve waits for its stop");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends at its stop");
    served.expect("a serve that leaves by its signal");
}

#[tokio::test]
async fn a_served_controller_lays_a_worker_written_through_its_holder() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let (shared, store) = (Arc::clone(&controller.shared), controller.store());
    let workers = controller.workers();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        let (wait, begun) = (Duration::from_secs(20), Instant::now());
        while shared.leading(Instant::now()).is_none() {
            assert!(begun.elapsed() < wait, "no first take");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let facts = |url: &str| WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            models: vec!["m".to_owned()],
            dp_size: 1,
            ..WorkerFacts::default()
        };
        let written = workers.upsert(&store, facts("http://w:8000"), Registrant::Control);
        let row = written.expect("the store took the registration").id();
        assert!(
            workers.object(row).is_some(),
            "the object stands at the write"
        );
        let revision = workers.read_row(row).expect("the row").revision;
        workers.remove(&store, row, revision).expect("a removal");
        assert!(workers.is_empty(), "the object left with its row");
        let around = store.upsert(facts("http://around:8000")).id();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(workers.object(around), None, "no task follows the table");
        stop.send(()).expect("the serve waits for its stop");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends at its stop");
    served.expect("a serve that leaves by its signal");
}

#[tokio::test]
async fn a_served_controller_probes_its_rows_while_it_leads() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    let engine = axum::Router::new().route("/health", axum::routing::get(|| async {}));
    let mut engines = JoinSet::new();
    engines.spawn(async move { axum::serve(listener, engine).await });

    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let (shared, store) = (Arc::clone(&controller.shared), controller.store());
    let workers = controller.workers();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        let (wait, begun) = (Duration::from_secs(20), Instant::now());
        while shared.leading(Instant::now()).is_none() {
            assert!(begun.elapsed() < wait, "no first take");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let url = format!("http://{addr}");
        let stated = WorkerFacts {
            key: url.clone(),
            engine: url,
            models: vec!["m".to_owned()],
            dp_size: 1,
            health: HealthPolicy {
                success_threshold: 1,
                ..HealthPolicy::default()
            },
            ..WorkerFacts::default()
        };
        let written = workers.upsert(&store, stated, Registrant::Control);
        let row = written.expect("the store took the registration").id();
        assert_eq!(
            workers.told_row(&store, row).map(|row| row.status),
            Some(WorkerStatus::Pending)
        );
        while workers.told_row(&store, row).map(|row| row.status) != Some(WorkerStatus::Ready) {
            assert!(begun.elapsed() < wait, "no probe readied the row");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        stop.send(()).expect("the serve waits for its stop");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends at its stop");
    served.expect("a serve that leaves by its signal");
}

#[tokio::test]
async fn a_served_controller_lets_a_stalled_restore_go_by_its_clock() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let shared = Arc::clone(&controller.shared);
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        let (wait, begun) = (Duration::from_secs(20), Instant::now());
        let since = begun
            .checked_sub(Duration::from_secs(60))
            .expect("the clock is past its first minute");
        shared.replication.stalled_since(since);
        assert_eq!(shared.replication.held(), 1);
        while shared.replication.held() != 0 {
            assert!(begun.elapsed() < wait, "the clock let nothing go");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        stop.send(()).expect("the serve waits for its stop");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends at its stop");
    served.expect("a serve that leaves by its signal");
}

#[tokio::test]
async fn a_serve_whose_deciding_thread_unwound_ends_with_an_error() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Told {
        BeforeTheServe,
        BeforeReady,
        AfterReady,
    }
    for told in [Told::BeforeTheServe, Told::BeforeReady, Told::AfterReady] {
        let controller = Controller::bind(valid()).await.expect("the listeners bind");
        let shared = Arc::clone(&controller.shared);
        let mut phase = controller.phase.subscribe();
        if told == Told::BeforeTheServe {
            shared.deciders.tell_unwound();
        }
        let unwinds = async move {
            if told == Told::AfterReady {
                let serving = |phase: &Phase| *phase == Phase::Serving;
                assert!(phase.wait_for(serving).await.is_ok(), "the serve is ready");
            }
            if told != Told::BeforeTheServe {
                shared.deciders.tell_unwound();
            }
        };
        let (served, ()) = timeout(Duration::from_secs(20), async {
            if told == Told::BeforeReady {
                tokio::join!(
                    Box::pin(controller.serve_with(pending(), pending(), std::future::ready(()))),
                    unwinds
                )
            } else {
                tokio::join!(controller.serve(pending()), unwinds)
            }
        })
        .await
        .expect("the serve ends within twenty seconds");
        assert!(
            matches!(served, Err(Error::DecisionThreadEnded)),
            "told {told:?}: {served:?}"
        );
    }
}

struct ReleasesSlowly {
    lease: MemoryLease,
    slow: Duration,
}

impl LeaseBackend for ReleasesSlowly {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if record.holder.is_empty() {
            thread::sleep(self.slow);
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[tokio::test]
async fn a_serve_that_leaves_by_an_error_while_it_leads_has_released_its_lease() {
    let mut lease = MemoryLease::new();
    let mut config = valid();
    // Leave room for both the slow release and scheduling delays.
    config.shutdown_grace = Duration::from_secs(30);
    let mut controller = Controller::bind(config).await.expect("the listeners bind");
    controller.elector = Elector::new(
        Box::new(ReleasesSlowly {
            lease: lease.clone(),
            slow: Duration::from_millis(300),
        }),
        "controller-0@127.0.0.1:1",
        ElectionSettings {
            duration: Duration::from_millis(300),
            renew_period: Duration::from_millis(20),
            renew_deadline: Duration::from_millis(200),
        },
    )
    .expect("the settings are in order");
    let fence = controller.elector.fence();
    let (fail, failed) = oneshot::channel::<()>();
    let serve = controller.serve_until(pending(), async move {
        let _ = failed.await;
        Error::Task("a listener failed".to_owned())
    });
    let fault = async {
        while fence.term() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        fail.send(()).expect("the serve waits for its fault");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async {
        tokio::join!(serve, fault)
    })
    .await
    .expect("the serve ends within its grace period");
    assert!(matches!(served, Err(Error::Task(_))), "{served:?}");
    let record = lease.read().expect("a read").expect("a record");
    assert!(
        record.holder.is_empty(),
        "the lease is released when the serve has returned: {record:?}"
    );
}

struct StallsRenewal {
    lease: MemoryLease,
    armed: Arc<AtomicBool>,
    entered: Option<oneshot::Sender<()>>,
    resume: sync_mpsc::Receiver<()>,
}

impl LeaseBackend for StallsRenewal {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if expected.is_some() && !record.is_released() && self.armed.load(Ordering::SeqCst) {
            if let Some(entered) = self.entered.take() {
                let _ = entered.send(());
                let _ = self.resume.recv();
            }
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

#[tokio::test]
async fn a_stop_during_a_stalled_renewal_waits_and_releases_the_lease() {
    let mut lease = MemoryLease::new();
    let prior = LeaseRecord {
        term: 1,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &prior).expect("seed"),
        ConditionalWriteOutcome::Done
    );
    let armed = Arc::new(AtomicBool::new(false));
    let (entered_tx, entered_rx) = oneshot::channel();
    let (resume_tx, resume_rx) = sync_mpsc::channel();
    let mut config = valid();
    config.shutdown_settle = Duration::ZERO;
    config.shutdown_grace = Duration::from_secs(30);
    let mut controller = Controller::bind(config).await.expect("the listeners bind");
    controller.elector = Elector::new(
        Box::new(StallsRenewal {
            lease: lease.clone(),
            armed: Arc::clone(&armed),
            entered: Some(entered_tx),
            resume: resume_rx,
        }),
        "controller-0@127.0.0.1:1",
        ElectionSettings {
            duration: Duration::from_millis(600),
            renew_period: Duration::from_millis(50),
            renew_deadline: Duration::from_millis(400),
        },
    )
    .expect("the settings are in order");
    let addresses = controller.addresses();
    let mut role = controller.shared.role.clone();
    let fence = controller.elector.fence();
    let (stop, stopped) = oneshot::channel::<()>();
    let mut serve = JoinSet::new();
    serve.spawn(async move { controller.serve(shutdown::requested(stopped)).await });
    let stalled = async {
        while fence.leader_term(Instant::now()) != Some(2) {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        armed.store(true, Ordering::SeqCst);
        entered_rx.await.expect("a renewal stalls");
    };
    timeout(Duration::from_secs(30), async {
        tokio::select! {
            () = stalled => {}
            ended = serve.join_next() => {
                panic!("the serve ended before the renewal stalled: {ended:?}");
            }
        }
    })
    .await
    .expect("the controller takes term 2 and stalls a renewal within 30 s");
    stop.send(()).expect("the serve waits for its stop");
    timeout(Duration::from_secs(30), async {
        while role.changed().await.is_ok() {}
        for addr in addresses
            .listeners
            .iter()
            .map(|listener| listener.addr)
            .chain([addresses.admin])
        {
            while TcpStream::connect(addr).await.is_ok() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    })
    .await
    .expect("the listeners and role task drain within 30 s");
    assert!(
        timeout(Duration::from_millis(100), serve.join_next())
            .await
            .is_err(),
        "the serve returned before the stalled renewal and release finished"
    );
    drop(resume_tx);
    timeout(Duration::from_secs(60), serve.join_next())
        .await
        .expect("the serve ends within its grace period")
        .expect("the serve task is present")
        .expect("the serve task joins")
        .expect("a clean stop");
    let record = lease.read().expect("a read").expect("a record");
    assert!(record.is_released(), "{record:?}");
    assert_eq!(record.term, 2);
    assert_eq!(
        record.released_by,
        Some(("controller-0@127.0.0.1:1".to_owned(), 2))
    );
}

fn polled<S>(mut stream: S) -> (JoinSet<()>, mpsc::Receiver<S::Item>)
where
    S: Stream + Send + Unpin + 'static,
    S::Item: Send,
{
    let (words, heard) = mpsc::channel(2);
    let mut poller = JoinSet::new();
    poller.spawn(async move {
        while let Some(word) = stream.next().await {
            if words.send(word).await.is_err() {
                return;
            }
        }
    });
    (poller, heard)
}

async fn word<T>(heard: &mut mpsc::Receiver<T>) -> T {
    timeout(Duration::from_secs(5), heard.recv())
        .await
        .expect("a word within five seconds")
        .expect("the stream is open")
}

async fn waiting_watch(
    gateways: &Service,
) -> (
    JoinSet<()>,
    mpsc::Receiver<Result<proto::WorkerEvent, tonic::Status>>,
) {
    let (wait, begun) = (Duration::from_secs(20), Instant::now());
    while gateways.leading(Instant::now()).is_err() {
        assert!(begun.elapsed() < wait, "no first take");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let mut watch = tonic::Request::new(proto::WatchWorkersRequest::default());
    watch.extensions_mut().insert(told("gateway-a"));
    let watching = gateways.watch_workers(watch).await.expect("opened");
    let (watcher, mut heard) = polled(watching.into_inner());
    word(&mut heard).await.expect("the rows, none yet");
    (watcher, heard)
}

#[tokio::test]
async fn a_serve_that_leaves_by_an_error_ends_a_watch_that_waits() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let gateways = Service::new(vec![Scope::Gateway], Arc::clone(&controller.shared));
    let (fail, failed) = oneshot::channel::<()>();
    let serve = controller.serve_until(pending(), async move {
        let _ = failed.await;
        Error::Task("a listener failed".to_owned())
    });
    let case = async {
        let (_watcher, mut heard) = waiting_watch(&gateways).await;
        fail.send(()).expect("the serve waits for its fault");
        let ended = word(&mut heard).await.expect_err("the word's end");
        assert_eq!(ended.code(), tonic::Code::Aborted);
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends within its grace period");
    assert!(matches!(served, Err(Error::Task(_))), "{served:?}");
}

#[tokio::test]
async fn a_watch_that_waits_ends_ahead_of_the_release_of_a_serve_that_left_by_an_error() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut config = valid();
    config.election.lease = election::LeasePlace::File(dir.path().join("lease"));
    config.shutdown_grace = Duration::from_secs(30);
    let controller = Controller::bind(config).await.expect("the listeners bind");
    let gateways = Service::new(vec![Scope::Gateway], Arc::clone(&controller.shared));
    let (fail, failed) = oneshot::channel::<()>();
    let returned = AtomicBool::new(false);
    let serve = async {
        let fault = async move {
            let _ = failed.await;
            Error::Task("a listener failed".to_owned())
        };
        let served = controller.serve_until(pending(), fault).await;
        returned.store(true, Ordering::SeqCst);
        served
    };
    let case = async {
        let (_watcher, mut heard) = waiting_watch(&gateways).await;
        // A write of the lease waits for this lock, the release too.
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(dir.path().join("lease.lock"))
            .expect("the lock file beside the lease");
        lock.lock().expect("the lease's lock");
        fail.send(()).expect("the serve waits for its fault");
        let ended = word(&mut heard).await.expect_err("the word's end");
        assert_eq!(ended.code(), tonic::Code::Aborted);
        assert!(
            !returned.load(Ordering::SeqCst),
            "the serve still waits for its release"
        );
        lock.unlock().expect("the lock is let go");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends within its grace period");
    assert!(matches!(served, Err(Error::Task(_))), "{served:?}");
}

#[tokio::test]
async fn a_serve_that_leaves_by_an_error_ends_a_decide_stream_still_open() {
    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let fence = controller.elector.fence();
    let (frames, inbound) = mpsc::channel(1);
    let open = decide::serve(
        Arc::clone(&controller.shared),
        &told("gateway-a"),
        ReceiverStream::new(inbound),
    );
    let Ok(open) = open else {
        panic!("a stream opens where nobody leads");
    };
    let (_poller, mut heard) = polled(open);
    let asked = frames.send(Ok(bed::frame(1, 1))).await;
    asked.expect("the stream reads its frames");
    let answer = word(&mut heard).await.expect("an answer");
    assert_eq!(bed::busy(&answer), Reason::NotLeader);
    let (fail, failed) = oneshot::channel::<()>();
    let serve = controller.serve_until(pending(), async move {
        let _ = failed.await;
        Error::Task("a listener failed".to_owned())
    });
    let case = async {
        while fence.term() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        fail.send(()).expect("the serve waits for its fault");
        let ended = word(&mut heard).await.expect_err("the stream's end");
        assert_eq!(
            (ended.code(), ended.message()),
            (tonic::Code::Unavailable, decide::CLOSING)
        );
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, case) })
        .await
        .expect("the serve ends within its grace period");
    assert!(matches!(served, Err(Error::Task(_))), "{served:?}");
}

#[tokio::test]
async fn a_serve_under_a_grace_period_the_clock_cannot_hold_leaves_with_its_lease_released() {
    for by_error in [false, true] {
        let mut lease = MemoryLease::new();
        let mut config = valid();
        config.shutdown_grace = Duration::MAX;
        let mut controller = Controller::bind(config).await.expect("the listeners bind");
        controller.elector = Elector::new(
            Box::new(ReleasesSlowly {
                lease: lease.clone(),
                slow: Duration::from_millis(500),
            }),
            "controller-0@127.0.0.1:1",
            ElectionSettings {
                duration: Duration::from_millis(300),
                renew_period: Duration::from_millis(20),
                renew_deadline: Duration::from_millis(200),
            },
        )
        .expect("the settings are in order");
        let fence = controller.elector.fence();
        let (leave, left) = oneshot::channel::<()>();
        let serve = async {
            if by_error {
                controller
                    .serve_until(pending(), async move {
                        let _ = left.await;
                        Error::Task("a listener failed".to_owned())
                    })
                    .await
            } else {
                controller
                    .serve(async move {
                        let _ = left.await;
                    })
                    .await
            }
        };
        let told = async {
            while fence.term() == 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            leave.send(()).expect("the serve waits for its leave");
        };
        let wait = timeout(Duration::from_secs(60), async { tokio::join!(serve, told) });
        let (served, ()) = Box::pin(wait).await.expect("the serve ends");
        if by_error {
            assert!(matches!(served, Err(Error::Task(_))), "{served:?}");
        } else {
            assert!(served.is_ok(), "{served:?}");
        }
        let record = lease.read().expect("a read").expect("a record");
        assert!(
            record.holder.is_empty(),
            "the lease is released when the serve has returned (by an error: {by_error}): {record:?}"
        );
    }
}

#[tokio::test]
async fn the_role_is_told_at_each_change_and_as_left_at_the_stop() {
    let mut elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the default settings are in order");
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(Duration::ZERO).1);
    let (stop, stopped) = watch::channel(false);
    let (told, mut role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), told));
    let mut told_as = async |leads: bool| {
        let reached = timeout(
            Duration::from_secs(5),
            role.wait_for(|told| told.is_some() == leads),
        )
        .await;
        assert!(
            matches!(reached, Ok(Ok(_))),
            "the role was not told as {leads}"
        );
    };

    phase.send_replace(Phase::Serving);
    assert!(matches!(
        elector.tick(Instant::now()),
        Ok(TickOutcome::Acquired { .. })
    ));
    steps.send_replace(ElectionObservation::default());
    told_as(true).await;
    assert!(elector.release().expect("a release"));
    steps.send_replace(ElectionObservation::default());
    told_as(false).await;
    assert!(matches!(
        elector.tick(Instant::now()),
        Ok(TickOutcome::Acquired { .. })
    ));
    steps.send_replace(ElectionObservation::default());
    told_as(true).await;
    stop.send_replace(true);
    told_as(false).await;
    assert!(
        teller.join_next().await.is_some(),
        "the teller ends at the stop"
    );
}

#[tokio::test]
async fn the_role_is_told_where_the_clock_alone_closes_the_fence() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(1500),
        renew_period: Duration::from_millis(100),
        renew_deadline: Duration::from_millis(500),
    };
    let mut elector =
        Elector::alone("controller-0@127.0.0.1:1", settings).expect("the settings are in order");
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(Duration::ZERO).1);
    let (_stop, stopped) = watch::channel(false);
    let (told, mut role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), told));
    let mut told_as = async |leads: bool| {
        let reached = timeout(
            Duration::from_secs(5),
            role.wait_for(|told| told.is_some() == leads),
        )
        .await;
        assert!(
            matches!(reached, Ok(Ok(_))),
            "the role was not told as {leads}"
        );
    };

    // Renew ahead of the clock to give the teller time to observe the open fence.
    phase.send_replace(Phase::Serving);
    let taken = Instant::now();
    assert!(matches!(
        elector.tick(taken),
        Ok(TickOutcome::Acquired { .. })
    ));
    let mut renewed = taken;
    for _ in 0..2 {
        renewed += settings.renew_deadline - Duration::from_millis(10);
        assert!(matches!(
            elector.tick(renewed),
            Ok(TickOutcome::Renewed { .. })
        ));
    }
    steps.send_replace(ElectionObservation::default());
    told_as(true).await;
    told_as(false).await;
    assert_eq!(elector.fence().leader_term(Instant::now()), None);
}

#[tokio::test]
async fn a_step_under_a_standing_leader_tells_the_watches_nothing() {
    async fn told_as(role: &mut watch::Receiver<Option<u64>>, leads: bool) {
        let reached = timeout(
            Duration::from_secs(5),
            role.wait_for(|told| told.is_some() == leads),
        )
        .await;
        assert!(
            matches!(reached, Ok(Ok(_))),
            "the role was not told as {leads}"
        );
    }
    let mut elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the default settings are in order");
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(Duration::ZERO).1);
    let (_stop, stopped) = watch::channel(false);
    let (told, mut role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), told));

    phase.send_replace(Phase::Serving);
    assert!(matches!(
        elector.tick(Instant::now()),
        Ok(TickOutcome::Acquired { .. })
    ));
    steps.send_replace(ElectionObservation::default());
    told_as(&mut role, true).await;
    // Yield to the teller without waiting for a timer.
    for _ in 0..3 {
        steps.send_replace(ElectionObservation::default());
        for _ in 0..100 {
            tokio::task::yield_now().await;
        }
    }
    assert!(
        !role.has_changed().expect("the teller holds the word"),
        "a step under a standing leader told the word again"
    );
    assert!(elector.release().expect("a release"));
    steps.send_replace(ElectionObservation::default());
    told_as(&mut role, false).await;
}

#[tokio::test]
async fn a_take_under_another_term_between_two_reads_is_another_word() {
    async fn names(role: &mut watch::Receiver<Option<u64>>, term: u64) {
        let told = |told: &Option<u64>| *told == Some(term);
        let reached = timeout(Duration::from_secs(5), role.wait_for(told)).await;
        assert!(matches!(reached, Ok(Ok(_))), "term {term} was not told");
    }
    let mut elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the default settings are in order");
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(Duration::ZERO).1);
    let (_stop, stopped) = watch::channel(false);
    let (told, mut role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), told));

    phase.send_replace(Phase::Serving);
    assert!(matches!(
        elector.tick(Instant::now()),
        Ok(TickOutcome::Acquired { .. })
    ));
    steps.send_replace(ElectionObservation::default());
    let first = elector.fence().term();
    names(&mut role, first).await;
    // Without an await, the teller on this thread cannot observe the gap.
    assert!(elector.release().expect("a release"));
    assert!(matches!(
        elector.tick(Instant::now()),
        Ok(TickOutcome::Acquired { .. })
    ));
    let second = elector.fence().term();
    assert_ne!(second, first, "a take is another term");
    steps.send_replace(ElectionObservation::default());
    names(&mut role, second).await;
}

#[tokio::test]
async fn a_take_under_a_serve_still_starting_is_told_as_its_term() {
    let mut elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the default settings are in order");
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(Duration::ZERO).1);
    let (_stop, stopped) = watch::channel(false);
    let (told, mut role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), told));
    let first = timeout(Duration::from_secs(5), role.changed()).await;
    assert!(matches!(first, Ok(Ok(()))), "the teller told no first word");
    assert_eq!(*role.borrow_and_update(), None);

    // Keep the fence open long enough to read the term even on a busy host.
    let mut renewed = Instant::now();
    assert!(matches!(
        elector.tick(renewed),
        Ok(TickOutcome::Acquired { .. })
    ));
    for _ in 0..10 {
        renewed += ElectionSettings::default().renew_deadline - Duration::from_millis(10);
        assert!(matches!(
            elector.tick(renewed),
            Ok(TickOutcome::Renewed { .. })
        ));
    }
    let term = elector.fence().term();
    let mut opened = role.clone();
    opened.mark_unchanged();
    steps.send_replace(ElectionObservation::default());
    let heard = timeout(Duration::from_secs(5), opened.changed()).await;
    assert!(
        matches!(heard, Ok(Ok(()))),
        "the step told the watch nothing"
    );
    assert_eq!(
        *opened.borrow_and_update(),
        Some(term),
        "the step under a serve still starting tells the term its fence holds"
    );

    phase.send_replace(Phase::Serving);
    for _ in 0..100 {
        tokio::task::yield_now().await;
    }
    assert!(
        !opened.has_changed().expect("the teller holds the word"),
        "the turn to serving told the term again"
    );
    assert!(elector.release().expect("a release"));
    steps.send_replace(ElectionObservation::default());
    let lost = timeout(Duration::from_secs(5), opened.changed()).await;
    assert!(matches!(lost, Ok(Ok(()))), "the loss was not told");
    assert_eq!(*opened.borrow_and_update(), None);
}

struct Unstepped {
    elector: Elector,
    steps: watch::Sender<ElectionObservation>,
    phase: watch::Sender<Phase>,
    watch: watch::Receiver<Option<u64>>,
    _serve: (watch::Sender<bool>, JoinSet<()>),
}

impl Unstepped {
    async fn new() -> Self {
        let settings = ElectionSettings {
            duration: Duration::from_millis(1500),
            renew_period: Duration::from_millis(100),
            renew_deadline: Duration::from_millis(500),
        };
        let mut elector = Elector::new(
            Box::new(MemoryLease::new()),
            "controller-0@127.0.0.1:1",
            settings,
        )
        .expect("the settings are in order");
        let (steps, stepped) = watch::channel(ElectionObservation::default());
        let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(Duration::ZERO).1);
        let (stop, stopped) = watch::channel(false);
        let (told, role) = watch::channel(None);
        let mut teller = JoinSet::new();
        teller.spawn(tell_role(readiness, stopped, Vec::new(), told));

        // For this empty shared lease the fence opens one renew deadline after the write.
        // Renewing ahead extends the window for this test without moving its start.
        phase.send_replace(Phase::Serving);
        let taken = Instant::now();
        assert_eq!(
            elector.tick(taken).expect("the take"),
            TickOutcome::Acquired { term: 1 }
        );
        let mut renewed = taken;
        for _ in 0..10 {
            renewed += settings.renew_deadline - Duration::from_millis(10);
            assert_eq!(
                elector.tick(renewed).expect("the renewal"),
                TickOutcome::Renewed { term: 1 }
            );
        }
        steps.send_replace(ElectionObservation::default());
        let mut first = role.clone();
        first.changed().await.expect("the teller tells the step");
        assert!(first.borrow().is_none());
        // Block the runtime's only thread so the clock opens the fence before the teller runs.
        thread::sleep(settings.renew_deadline);
        assert_eq!(elector.fence().leader_term(Instant::now()), Some(1));
        let mut watch = role.clone();
        assert!(watch.borrow_and_update().is_none());
        Self {
            elector,
            steps,
            phase,
            watch,
            _serve: (stop, teller),
        }
    }

    async fn hears(&mut self, what: &str) {
        let heard = timeout(Duration::from_secs(5), self.watch.changed()).await;
        assert!(
            matches!(heard, Ok(Ok(()))),
            "{what} was not told to a watch that stood under the word: {heard:?}"
        );
        assert!(self.watch.borrow().is_none());
    }
}

#[tokio::test]
async fn a_watch_admitted_before_the_role_was_told_as_leading_hears_the_drain() {
    let mut serve = Unstepped::new().await;
    serve.phase.send_replace(Phase::Draining);
    serve.hears("the drain").await;
}

#[tokio::test]
async fn a_watch_admitted_before_the_role_was_told_as_leading_hears_the_loss_of_its_lead() {
    let mut serve = Unstepped::new().await;
    assert!(serve.elector.release().expect("a release"));
    serve.steps.send_replace(ElectionObservation::default());
    serve.hears("the lead's loss").await;
}

type Door<'a> = (&'a [Scope], Layer);

async fn followed(doors: &[Door<'_>]) -> (Vec<u16>, Result<u16, NoFollow>) {
    let mut listeners = Vec::new();
    for &(scopes, layer) in doors {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        listeners.push(Bound {
            name: "listener".to_owned(),
            scopes: scopes.to_vec(),
            addr: listener.local_addr().expect("its address"),
            listener: TcpIncoming::from(listener),
            server: Server::builder(),
            tls: None,
            layer,
        });
    }
    let ports = listeners.iter().map(|bound| bound.addr.port()).collect();
    (
        ports,
        following(&listeners, "controller-0").map(|(port, _)| port),
    )
}

#[tokio::test]
async fn a_replica_follows_at_its_replication_listener_that_takes_a_name_in_the_clear() {
    let gateway: Door<'_> = (&[Scope::Gateway, Scope::Control], Layer::AsTold);
    let unnamed: Door<'_> = (&[Scope::Replication], Layer::Off);
    let open: Door<'_> = (&[Scope::Control, Scope::Replication], Layer::AsTold);
    assert_eq!(followed(&[]).await.1, Err(NoFollow::Listener));
    assert_eq!(followed(&[gateway]).await.1, Err(NoFollow::Listener));
    assert_eq!(
        followed(&[gateway, unnamed]).await.1,
        Err(NoFollow::Principal)
    );
    let (ports, port) = followed(&[gateway, unnamed, open]).await;
    assert_eq!(port.ok(), ports.last().copied());
}

#[tokio::test]
async fn a_replica_follows_under_a_shared_lease_alone_and_is_synced_within_its_poll_interval() {
    let mut alone = Controller::bind(valid()).await.expect("the listeners bind");
    alone
        .identity_as_told("replication")
        .expect("a listener of the configuration");
    assert_eq!(alone.follows().err(), Some(NoFollow::Lease));
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut config = valid();
    config.election.lease = election::LeasePlace::File(dir.path().join("lease"));
    config.load_poll_interval = Duration::from_secs(30);
    let mut replica = Controller::bind(config).await.expect("the listeners bind");
    assert_eq!(replica.follows().err(), Some(NoFollow::Principal));
    replica
        .identity_as_told("replication")
        .expect("a listener of the configuration");
    let port = replica
        .addresses()
        .of(Scope::Replication)
        .map(|addr| addr.port());
    assert_eq!(replica.follows().ok().map(|(port, _)| port), port);
    replica.phase.send_replace(Phase::Serving);
    assert_eq!(replica.readiness.read().0, State::Follower);
    replica.lag.follow();
    assert_eq!(replica.readiness.read().0, State::Syncing);
    // Here the configured poll interval exceeds the two-heartbeat minimum for sync expiry.
    let at = Instant::now();
    replica.lag.of_one_take();
    replica.lag.applied(at);
    let (age, lapse) = replica.shared.sync(at).expect("a frame applied");
    assert_eq!(lapse, Lapse::At(at - age + Duration::from_secs(30)));
}

#[tokio::test]
async fn mutual_tls_enables_replication_and_requires_a_fixed_port() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut config = valid();
    config.election.lease = election::LeasePlace::File(dir.path().join("lease"));
    let identity = rcgen::generate_simple_self_signed(vec![config.controller_id.clone()])
        .expect("a replica certificate");
    let cert = dir.path().join("replica.pem");
    let key = dir.path().join("replica.key");
    std::fs::write(&cert, identity.cert.pem()).expect("a certificate");
    std::fs::write(&key, identity.signing_key.serialize_pem()).expect("a key");
    let listener = config
        .listeners
        .iter()
        .position(|listener| listener.scopes.contains(&Scope::Replication))
        .expect("the replication listener");
    config.listeners[listener].tls = Some(Tls::of(cert.clone(), key.clone(), None));
    let mut server = Controller::bind(config.clone()).await.expect("server TLS");
    server
        .identity_as_told("replication")
        .expect("no client CA");
    assert_eq!(server.follows().err(), Some(NoFollow::ClientCa));
    assert!(server.tell_follows().is_none());
    assert_eq!(
        server.metrics.replication_off_line().as_deref(),
        Some("smg_grand_central_replication_off 1")
    );
    config.listeners[listener].tls = Some(Tls::of(cert.clone(), key, Some(cert)));
    let mut staged = config.clone();
    staged.controller_id.make_ascii_uppercase();
    let staged = Controller::bind(staged).await.expect("an inbound listener");
    assert_eq!(staged.follows().err(), Some(NoFollow::CertificateName));
    assert!(staged.tell_follows().is_none());
    assert_eq!(
        staged.metrics.replication_off_line().as_deref(),
        Some("smg_grand_central_replication_off 1")
    );
    let mut replica = Controller::bind(config).await.expect("the listeners bind");
    assert!(matches!(replica.tell_follows(), Some((_, Some(_)))));
    assert_eq!(
        replica.metrics.replication_off_line().as_deref(),
        Some("smg_grand_central_replication_off 0")
    );
    assert_eq!(
        replica.identity_as_told("replication"),
        Err(ConfigError::AsToldBesideClientCa("replication".to_owned()))
    );
    assert_eq!(
        replica.names_its_port(),
        Err(ConfigError::ReplicationPortUnnamed(
            "replication".to_owned()
        ))
    );
}

#[tokio::test]
async fn a_replica_under_a_shared_lease_that_follows_no_leader_reads_replication_off() {
    let read = |off: &str| Some(format!("smg_grand_central_replication_off {off}"));
    let mut alone = Controller::bind(valid()).await.expect("the listeners bind");
    alone
        .identity_as_told("replication")
        .expect("a listener of the configuration");
    assert!(alone.tell_follows().is_none());
    assert_eq!(alone.metrics.replication_off_line(), read("0"));
    let dir = tempfile::tempdir().expect("a temp dir");
    let mut config = valid();
    config.election.lease = election::LeasePlace::File(dir.path().join("lease"));
    let unnamed = Controller::bind(config.clone())
        .await
        .expect("the listeners bind");
    assert!(unnamed.tell_follows().is_none());
    assert_eq!(unnamed.metrics.replication_off_line(), read("1"));
    let mut open = Controller::bind(config).await.expect("the listeners bind");
    open.identity_as_told("replication")
        .expect("a listener of the configuration");
    let port = open
        .addresses()
        .of(Scope::Replication)
        .map(|addr| addr.port());
    let (dialed, tls) = open.tell_follows().expect("a plaintext dial");
    assert_eq!(Some(dialed), port);
    assert!(tls.is_none());
    assert_eq!(open.metrics.replication_off_line(), read("0"));
}

#[tokio::test]
async fn the_bind_puts_the_door_under_the_fence_of_a_shared_lease() {
    let alone = Controller::bind(valid()).await.expect("the listeners bind");
    assert!(alone.shared.generations.source_writes());
    assert!(!alone.shared.generations.starts_deferred());

    let dir = tempfile::tempdir().expect("a temp dir");
    let mut config = valid();
    config.election.lease = election::LeasePlace::File(dir.path().join("lease"));
    let replica = Controller::bind(config).await.expect("the listeners bind");
    let fence = replica.elector.fence();
    assert_eq!(fence.leader_term(Instant::now()), None, "it has not led");
    assert!(!replica.shared.generations.source_writes());
    assert!(replica.shared.generations.starts_deferred());
}

#[tokio::test]
async fn a_replica_that_follows_is_refused_port_zero_before_it_serves() {
    let mut config = valid();
    assert_eq!(unnamed_port(&config.listeners), Some("replication"));
    let mut alone = Controller::bind(valid()).await.expect("the listeners bind");
    alone
        .identity_as_told("replication")
        .expect("a listener of the configuration");
    assert_eq!(alone.names_its_port(), Ok(()));
    let dir = tempfile::tempdir().expect("a temp dir");
    config.election.lease = election::LeasePlace::File(dir.path().join("lease"));
    let mut replica = Controller::bind(config.clone())
        .await
        .expect("the listeners bind");
    assert_eq!(replica.names_its_port(), Ok(()));
    replica
        .identity_as_told("replication")
        .expect("a listener of the configuration");
    let refused = ConfigError::ReplicationPortUnnamed("replication".to_owned());
    assert_eq!(replica.names_its_port(), Err(refused.clone()));
    match timeout(Duration::from_secs(10), replica.serve(pending())).await {
        Ok(Err(Error::Config(told))) => assert_eq!(told, refused),
        other => panic!("the refusal, not {other:?}"),
    }
    for listener in &mut config.listeners {
        listener.addr.set_port(30_100);
    }
    assert_eq!(unnamed_port(&config.listeners), None);
}

#[tokio::test]
async fn a_standbys_word_follows_its_sync_with_no_step_of_the_election() {
    use std::{convert::Infallible, future::Future};

    use tonic_health::{
        pb::{
            health_check_response::ServingStatus as Word, health_server::Health as _,
            HealthCheckRequest,
        },
        server::{health_reporter, HealthService},
    };

    use crate::store::MemoryStore;

    async fn told(
        teller: &mut (impl Future<Output = Infallible> + Unpin),
        service: &HealthService,
        wanted: Word,
    ) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let overall = HealthCheckRequest {
                service: String::new(),
            };
            let answer = service.check(tonic::Request::new(overall)).await;
            let word = answer.expect("the overall name is known").into_inner();
            if word.status() == wanted {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "the word is not {wanted:?} after ten seconds"
            );
            tokio::select! {
                never = &mut *teller => match never {},
                () = tokio::time::sleep(Duration::from_millis(5)) => {}
            }
        }
    }

    let (elector, _phase, _steps, _) = fenced();
    // Allow for scheduling delays while keeping the lapse short enough to wait out.
    let bound = Duration::from_secs(1);
    let (writer, lag) = Lag::new(bound);
    writer.of_one_take();
    writer.follow();
    let (_standing, stepped) = watch::channel(ElectionObservation::default());
    let (phase, role) = detached(elector.fence(), stepped, Arc::clone(&lag));
    phase.send_replace(Phase::Serving);
    let (reporter, _server) = health_reporter();
    let service = HealthService::from_health_reporter(reporter.clone());
    let store = MemoryStore::new();
    let reporters = [reporter];
    let teller = tell_readiness(role, &reporters, None, true, "controller-0", &store);
    tokio::pin!(teller);

    told(&mut teller, &service, Word::NotServing).await;
    let first = Instant::now();
    writer.applied(first);
    told(&mut teller, &service, Word::Serving).await;
    told(&mut teller, &service, Word::NotServing).await;
    // The frame is dated within the sync interval but applied after sync lapses.
    writer.applied(first + bound - Duration::from_millis(1));
    told(&mut teller, &service, Word::Serving).await;
}

#[tokio::test]
async fn controller_loads_returns_the_gated_decider_channel_not_raw_monitor() {
    use smg_worker::load::state::{one_rank_load, LoadSnapshot};

    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    let mut loads = controller.loads();
    assert!(
        loads.same_channel(&controller.shared.loads),
        "Controller::loads() must return the gated decider channel shared with DecisionSlots"
    );
    assert!(
        !loads.same_channel(&controller.monitor.loads()),
        "Controller::loads() must not expose the raw monitor channel ahead of tell_engine"
    );
    let snap = LoadSnapshot::from_loads_for_test(vec![(
        "http://gated-load-0:8000".into(),
        one_rank_load(7, 0.1, 1_000.0),
    )]);
    controller.decider_loads_tx.send_replace(Arc::clone(&snap));
    assert_eq!(loads.has_changed().ok(), Some(true));
    assert!(Arc::ptr_eq(&loads.borrow_and_update(), &snap));
}

#[tokio::test]
async fn completion_credits_survive_monitor_publish_ahead_of_decider_channel() {
    use smg_worker::common_proto::EngineLoad;

    use crate::{
        document::spec::{AppliedSpec, PolicySpec},
        engine::view::{Role, WireModes},
        service::controller::{
            decision_slots::Part,
            frame_decision::{self, filing, FrameBuffers},
            frame_loads, lifecycle,
            wire::Checked,
        },
        store::{GatewayId, Hand, MemoryStore},
    };

    let controller = Controller::bind(valid()).await.expect("the listeners bind");
    MemoryStore::set_term(&controller.store, 1);
    let mut doc = PolicySpec::preset("least_load").expect("least_load preset");
    doc.generation = 1;
    let spec = AppliedSpec::validate(&doc).expect("valid preset");
    controller.store.apply(spec).expect("apply spec");

    let objects = controller.workers.holder();
    let w0 = bed::written_ready(
        &controller.store,
        &objects,
        WorkerFacts {
            key: "http://credit-0:8000".into(),
            engine: "http://credit-0:8000".into(),
            incarnation: 1,
            role: Role::Single,
            wire_modes: WireModes::HTTP,
            models: vec!["m".into()],
            ..WorkerFacts::default()
        },
    );
    let obj0 = objects.object_of(w0).expect("worker 0 object");

    let t0 = Instant::now();
    let gateway = GatewayId(7);
    let hand = Hand::new(gateway);
    let req = Checked::new(bed::frame_for("m", 1, 42)).expect("valid frame");
    let taken = bed::taken_at(&req, gateway, (t0, t0), None);
    let mut frames = FrameBuffers::default();
    let own = Part::default();
    let initial_loads = Arc::clone(&controller.shared.loads.borrow());
    let lease = controller.store.deciding(|world| {
        let (decision, booked) = frame_decision::decide(
            &controller.store,
            world,
            &objects,
            &taken,
            &mut frames,
            &initial_loads,
            &own,
        )
        .expect("engine decides");
        filing::issue(
            &controller.store,
            world,
            &objects,
            &taken,
            1,
            &decision,
            booked,
        )
        .expect("lease issues")
        .expect("single lease")
    });
    let lease_id = lease.id.0;
    lifecycle::dispatched(
        &controller.store,
        &hand,
        &proto::Dispatched {
            lease_id,
            target_index: 0,
            side: proto::Side::Single.into(),
            since_decision_micros: 100,
        },
        t0 + Duration::from_millis(50),
    )
    .expect("dispatched");

    let held = controller.store.deciding(|world| {
        world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count")
            .0
            .credits()
            .held(w0)
    });
    assert!(held >= 1, "dispatch must be recorded before load reports");

    let push_running = |used_tokens, at| {
        controller.monitor.push_for_test(
            &obj0,
            &EngineLoad {
                running_requests: 1,
                num_used_tokens: Some(used_tokens),
                max_total_num_tokens: Some(1_000),
                load_only: true,
                ..EngineLoad::default()
            },
            at,
        );
        Arc::clone(&controller.monitor.loads().borrow())
    };

    // P1: monitor and decider both observe P1.
    let t1 = t0 + Duration::from_secs(2);
    let p1 = push_running(100, t1);
    let (p1_pub, _, p1_complete) = p1
        .scored_coverage_for(obj0.as_ref())
        .expect("p1 scored coverage");
    assert!(p1_complete.is_some(), "p1 must have complete ranks");
    controller
        .store
        .deciding(|w| frame_loads::tell(w, &objects, &p1, t1));
    controller.decider_loads_tx.send_replace(Arc::clone(&p1));

    // P2: monitor publishes P2 while decider_loads_tx still holds P1.
    let t2 = t0 + Duration::from_secs(4);
    let p2 = push_running(200, t2);
    let (p2_pub, _, p2_complete) = p2
        .scored_coverage_for(obj0.as_ref())
        .expect("p2 scored coverage");
    assert!(p2_complete.is_some(), "p2 must have complete ranks");
    assert!(p2_pub > p1_pub, "p2 publication must advance past p1");
    assert!(Arc::ptr_eq(&controller.shared.loads.borrow(), &p1));
    assert!(Arc::ptr_eq(&controller.monitor.loads().borrow(), &p2));

    let mut own_failed = lifecycle::OwnFailed::default();
    lifecycle::completed(
        &controller.store,
        &hand,
        &objects,
        &mut own_failed,
        &proto::Completed {
            lease_id,
            side: proto::Side::Single.into(),
            served: w0.0,
            status: 200,
            class: proto::completed::Class::Ok.into(),
            ttft_micros: 15_000,
            tokens_in: 64,
            tokens_out: 16,
            duration_micros: 5_000_000,
            tokens_cached: 0,
        },
    )
    .expect("completed");

    // Now tell_engine catches up with P2.
    controller
        .store
        .deciding(|w| frame_loads::tell(w, &objects, &p2, t2));
    controller.decider_loads_tx.send_replace(Arc::clone(&p2));

    let credited = controller.store.deciding(|world| {
        let (count, delay) = world
            .spec()
            .engine()
            .counting_ended()
            .next()
            .expect("count");
        count.credits().tally.load().get(&(w0, 0)).map_or(0, |row| {
            row.release_counting(world.micros(t2), p2_pub, delay)
        })
    });
    assert_eq!(
        credited, 1,
        "completion arriving between monitor publish and tell_engine must not be dropped"
    );
}
