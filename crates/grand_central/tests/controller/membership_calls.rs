#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "this binary reads one admin page; the other helpers are the listeners' tests'"
)]
#[path = "../common/net.rs"]
mod net;
#[expect(
    dead_code,
    reason = "the failover helpers are the replicas case's and the election cells'"
)]
#[path = "../common/replicas.rs"]
mod replicas;
#[path = "../common/shutdown.rs"]
mod shutdown;

use std::{
    ffi::OsStr,
    io::Write,
    net::SocketAddr,
    sync::Arc,
    time::{Duration, Instant},
};

use net::{http_get, loopback};
use openai_protocol::worker::RuntimeType;
use replicas::{Lease, Record, Replica};
use smg_grand_central::{
    engine::WorkerId,
    service::{
        controller::{Config, Controller, Listener, Scope, State, SERVICE_NAME},
        elector::ElectionSettings,
        proto::{
            self, grand_central_client::GrandCentralClient, register_worker_request::Mode,
            worker_event::Event,
        },
    },
    store::{GatewayId, LeaseRecord, LeaseState, PickRecord, WorkerRow, WorkerStatus},
    tracking::{Lease as TrackedLease, LeaseId, Outcome, Side, TransportClass},
};
use tokio::{net::TcpListener, sync::oneshot, task::JoinSet};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Code, Request};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};

/// Allow for a busy host without losing the initial leader. Agreement must still have
/// time to observe leadership if it starts one renew deadline after acquisition.
fn settings() -> ElectionSettings {
    let mut settings = ElectionSettings::default();
    settings.duration = Duration::from_secs(60);
    settings.renew_period = Duration::from_millis(500);
    settings.renew_deadline = Duration::from_secs(10);
    settings
}

async fn client(addr: SocketAddr) -> GrandCentralClient<Channel> {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    GrandCentralClient::new(channel)
}

fn stated<T>(message: T) -> Request<T> {
    let mut request = Request::new(message);
    request.metadata_mut().insert(
        "x-smg-principal",
        AsciiMetadataValue::from_static("operator-a"),
    );
    request
}

async fn word(addr: SocketAddr) -> ServingStatus {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    HealthClient::new(channel)
        .check(HealthCheckRequest {
            service: SERVICE_NAME.to_owned(),
        })
        .await
        .expect("the health service knows the name")
        .into_inner()
        .status()
}

async fn word_within(addr: SocketAddr, wanted: ServingStatus, bound: Duration) -> ServingStatus {
    let started = Instant::now();
    loop {
        let now = word(addr).await;
        if now == wanted || started.elapsed() > bound {
            return now;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn mock_engine() -> (SocketAddr, oneshot::Sender<()>) {
    let listener = TcpListener::bind(loopback()).await.expect("a port");
    let addr = listener.local_addr().expect("its address");
    // A port handed out again keeps a finished engine's overrides.
    mock_worker::overrides::fresh_for_port(addr.port());
    let cfg = Arc::new(mock_worker::config::Config {
        grpc_base_port: addr.port(),
        grpc_count: 1,
        grpc_dp_size: 1,
        grpc_wire: mock_worker::config::SchedulerWire::Vllm,
        loads_like: mock_worker::engine::LoadsLike::Vllm,
        realistic: true,
        ..mock_worker::config::Config::default()
    });
    let (stop, stopped) = oneshot::channel();
    let mut served = JoinSet::new();
    served.spawn(mock_worker::grpc::serve_with_listener_until(
        cfg,
        listener,
        async move {
            let _ = stopped.await;
        },
    ));
    served.detach_all();
    (addr, stop)
}

fn spec(url: &str) -> proto::WorkerSpec {
    let mut worker_spec = proto::WorkerSpec::default();
    url.clone_into(&mut worker_spec.url);
    worker_spec.wire = proto::WireMode::Grpc as i32;
    worker_spec.role = proto::Role::Single as i32;
    RuntimeType::Vllm
        .as_str()
        .clone_into(&mut worker_spec.runtime);
    worker_spec.models = vec!["model-a".to_owned()];
    worker_spec
}

fn unchecked(url: &str) -> proto::WorkerSpec {
    let mut worker_spec = spec(url);
    worker_spec.health_policy = Some({
        let mut health_policy = proto::HealthPolicy::default();
        health_policy.disabled = true;
        health_policy
    });
    worker_spec
}

fn ask(spec: proto::WorkerSpec, mode: Mode) -> proto::RegisterWorkerRequest {
    let mut register_worker_request = proto::RegisterWorkerRequest::default();
    register_worker_request.spec = Some(spec);
    register_worker_request.mode = mode as i32;
    register_worker_request.wait_ready = false;
    register_worker_request
}

fn row_of(event: &proto::WorkerEvent) -> proto::WorkerRow {
    match event.event.clone() {
        Some(Event::Registered(row) | Event::Relabelled(row)) => Some(row),
        Some(Event::Replaced(replaced)) => replaced.new,
        _ => None,
    }
    .expect("an answer that carries a row")
}

fn counter(scrape: &str, name: &str) -> Option<u64> {
    scrape
        .lines()
        .find_map(|line| line.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_leader_takes_a_fleet_through_the_door_and_reads_the_load_of_the_engine_it_was_given() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    let mut replicas: Vec<Replica> = ["replica-a", "replica-b"]
        .iter()
        .map(|id| {
            let named = ["--identity-as-told", "control"].map(OsStr::new);
            Replica::start_with(id, Lease::File(&lease), settings(), 0, &named).expect("a start")
        })
        .collect();
    let mut record = Record::default();
    let (leader, term) = record.agreed(&mut replicas).await.expect("one leader");
    let follower = 1 - leader;
    let (engine, _engine_stop) = mock_engine().await;
    let phantom = |n: u8| format!("http://127.0.0.1:9/engine-{n}");

    assert_eq!(
        word_within(
            replicas[leader].control,
            ServingStatus::Serving,
            Duration::from_secs(10)
        )
        .await,
        ServingStatus::Serving
    );
    assert_eq!(
        word(replicas[follower].control).await,
        ServingStatus::NotServing
    );
    for replica in &replicas {
        for addr in [replica.gateway, replica.replication] {
            assert_eq!(word(addr).await, ServingStatus::NotServing);
        }
    }

    let mut at_follower = client(replicas[follower].control).await;
    let refused = at_follower
        .register_worker(stated(ask(spec(&phantom(1)), Mode::Add)))
        .await
        .expect_err("a follower takes no write");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::FailedPrecondition, "this replica does not lead")
    );
    // Even on the control listener, the `google.rpc.Status` details name the leader's gateway.
    let named = replicas::not_leader(&refused);
    assert_eq!(named.leader_address, replicas[leader].gateway.to_string());

    let mut operator = client(replicas[leader].control).await;
    let unnamed = operator
        .register_worker(ask(spec(&phantom(1)), Mode::Add))
        .await
        .expect_err("no principal stands on the call");
    assert_eq!(unnamed.code(), Code::Unauthenticated);
    let mut rows = Vec::new();
    let mut counted_from = None;
    for n in 1..=3 {
        let told = operator
            .register_worker(stated(ask(spec(&phantom(n)), Mode::Add)))
            .await
            .expect("registered")
            .into_inner();
        assert!(matches!(told.event, Some(Event::Registered(_))), "{told:?}");
        assert_eq!((told.membership_epoch, told.term), (u64::from(n), term));
        let row = row_of(&told);
        // The first reply reveals the process's random starting count under this term.
        let first = *counted_from.get_or_insert(row.incarnation);
        assert_eq!(first >> (u64::BITS - LeaseId::TERM_BITS), term);
        assert_eq!(
            (row.url.as_str(), row.incarnation, row.revision, row.status),
            (
                phantom(n).as_str(),
                first + (u64::from(n) - 1),
                1,
                proto::WorkerStatus::Pending as i32
            )
        );
        rows.push(row);
    }

    let engine_url = format!("http://{engine}");
    let mut with_port = unchecked(&engine_url);
    with_port.pairing = Some({
        let mut pairing_descriptor = proto::PairingDescriptor::default();
        pairing_descriptor.bootstrap_port = 8_998;
        pairing_descriptor
    });
    let mut waited = ask(with_port, Mode::Add);
    waited.wait_ready = true;
    let told = operator
        .register_worker(stated(waited))
        .await
        .expect("registered")
        .into_inner();
    let ready = row_of(&told);
    assert_eq!(
        (ready.status, ready.revision, told.membership_epoch),
        (proto::WorkerStatus::Ready as i32, 1, 5)
    );
    assert_eq!(
        ready.pairing.as_ref().map(|pairing| pairing.bootstrap_port),
        Some(8_998)
    );

    let again = operator
        .register_worker(stated(ask(spec(&phantom(1)), Mode::Add)))
        .await
        .expect_err("the URL stands");
    assert_eq!(again.code(), Code::AlreadyExists);
    let same = operator
        .register_worker(stated(ask(spec(&phantom(1)), Mode::Upsert)))
        .await
        .expect("answered")
        .into_inner();
    assert_eq!((row_of(&same), same.membership_epoch), (rows[0].clone(), 5));
    let mut labelled = spec(&phantom(1));
    labelled.labels = [("tier".to_owned(), "gold".to_owned())].into();
    let moved = operator
        .register_worker(stated(ask(labelled, Mode::Upsert)))
        .await
        .expect("relabelled")
        .into_inner();
    assert!(
        matches!(moved.event, Some(Event::Relabelled(_))),
        "{moved:?}"
    );
    assert_eq!(
        (
            row_of(&moved).revision,
            row_of(&moved).id,
            moved.membership_epoch
        ),
        (2, rows[0].id, 6)
    );
    let replaced = operator
        .register_worker(stated(ask(spec(&phantom(2)), Mode::Replace)))
        .await
        .expect("replaced")
        .into_inner();
    let Some(Event::Replaced(replaced)) = replaced.event else {
        panic!("a replace answers both rows: {replaced:?}");
    };
    assert_eq!(replaced.old, Some(rows[1].clone()));
    let new = replaced.new.expect("the new row");
    assert_eq!(
        (new.incarnation, new.revision),
        (rows[0].incarnation + 4, 1)
    );
    assert_ne!(new.id, rows[1].id);

    let mut patch = proto::PatchWorkerRequest::default();
    patch.worker_id = rows[2].id;
    patch.labels = [("lane".to_owned(), "b".to_owned())].into();
    patch.revision = rows[2].revision;
    let patched = operator
        .patch_worker(stated(patch.clone()))
        .await
        .expect("patched")
        .into_inner();
    assert_eq!(
        row_of(&patched).labels,
        [("lane".to_owned(), "b".to_owned())].into()
    );
    let stale = operator
        .patch_worker(stated(patch))
        .await
        .expect_err("a stale revision");
    assert_eq!(
        (stale.code(), stale.message()),
        (Code::FailedPrecondition, "the row is at revision 2")
    );

    let mut wide = spec(&phantom(9));
    wide.dp_size = 65;
    let refused = operator
        .register_worker(stated(ask(wide, Mode::Add)))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::InvalidArgument);
    assert!(
        refused.message().starts_with("spec.dp_size: "),
        "{}",
        refused.message()
    );

    let long = spec(&format!("grpc://{}", "u".repeat(1_400_000)));
    let refused = operator
        .register_worker(stated(ask(long, Mode::Add)))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::InvalidArgument);
    assert!(
        refused.message().starts_with("spec.url: "),
        "{}",
        refused.message()
    );

    let drain = {
        let mut deregister_worker_request = proto::DeregisterWorkerRequest::default();
        deregister_worker_request.worker_id = rows[2].id;
        deregister_worker_request.revision = 2;
        deregister_worker_request.drain = true;
        deregister_worker_request
    };
    let draining = operator
        .deregister_worker(stated(drain))
        .await
        .expect("draining")
        .into_inner();
    assert_eq!(
        draining.event,
        Some(Event::Status({
            let mut status_changed = proto::StatusChanged::default();
            status_changed.worker_id = rows[2].id;
            status_changed.old = proto::WorkerStatus::Pending as i32;
            status_changed.new = proto::WorkerStatus::Draining as i32;
            status_changed.health = proto::HealthFlag::Draining as u32;
            status_changed
        }))
    );
    let mut removal = drain;
    removal.drain = false;
    let removed = operator
        .deregister_worker(stated(removal))
        .await
        .expect("removed")
        .into_inner();
    assert_eq!(
        removed.event,
        Some(Event::Removed({
            let mut removed = proto::Removed::default();
            removed.worker_id = rows[2].id;
            removed.registration_key = phantom(3);
            removed.revision = 2;
            removed.draining = true;
            removed
        }))
    );

    // Simulate a lost removal reply. Retrying after the URL is reused must spare the
    // new registration even when the revisions match.
    let first = row_of(
        &operator
            .register_worker(stated(ask(spec(&phantom(4)), Mode::Add)))
            .await
            .expect("registered")
            .into_inner(),
    );
    let mut lost = proto::DeregisterWorkerRequest::default();
    lost.worker_id = first.id;
    lost.revision = first.revision;
    lost.drain = false;
    operator
        .deregister_worker(stated(lost))
        .await
        .expect("removed");
    let second = row_of(
        &operator
            .register_worker(stated(ask(spec(&phantom(4)), Mode::Add)))
            .await
            .expect("registered again")
            .into_inner(),
    );
    assert_eq!(second.revision, first.revision);
    assert_ne!(second.id, first.id);
    let retried = operator
        .deregister_worker(stated(lost))
        .await
        .expect_err("the retry names a registration that left");
    assert_eq!(retried.code(), Code::NotFound);

    // The one ready engine streams fresh load records, so the leader skips a poll.
    // The follower has no registrations here and thus no polls to suppress.
    let left = "smg_grand_central_load_polls_total{mode=\"suppressed\"}";
    let requests = ["running", "waiting"].map(|state| {
        format!(
            r#"smg_engine_{state}_requests{{worker="{engine_url}",model="model-a",dp_rank="0",role="null"}}"#
        )
    });
    let started = Instant::now();
    let streamed = loop {
        let (status, scrape) = http_get(replicas[leader].admin, "/metrics")
            .await
            .expect("the leader's scrape");
        assert_eq!(status, 200);
        let ticks = counter(&scrape, left);
        let counts = requests.each_ref().map(|name| counter(&scrape, name));
        if ticks.is_some_and(|ticks| ticks > 0) && counts == [Some(0); 2] {
            assert_eq!(
                counter(&scrape, r#"smg_workers_overloaded{model="model-a"}"#),
                Some(0)
            );
            break ticks;
        }
        assert!(
            started.elapsed() < 2 * Config::DEFAULT_LOAD_POLL_INTERVAL + Duration::from_secs(20),
            "expected a suppressed poll and an idle engine, got {ticks:?} ticks and {counts:?} requests"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    };
    writeln!(
        std::io::stdout(),
        "the leader left {streamed:?} ticks to the engine's stream {:?} after its registration",
        started.elapsed()
    )
    .expect("stdout");
    let (_, scrape) = http_get(replicas[follower].admin, "/metrics")
        .await
        .expect("the follower's scrape");
    assert_eq!(
        counter(&scrape, "smg_grand_central_load_rows_total"),
        Some(0)
    );
    assert_eq!(counter(&scrape, left), Some(0));
    record.check().expect("the election's promise held");
}

fn listener(name: &str, scopes: &[Scope]) -> Listener {
    Listener::of(name.to_owned(), loopback(), scopes.to_vec(), None)
}

fn config() -> Config {
    let mut config = Config::of(
        "door-0".to_owned(),
        vec![
            listener("gateway", &[Scope::Gateway]),
            listener("control", &[Scope::Control]),
            listener("replication", &[Scope::Replication]),
        ],
        loopback(),
    );
    config.shutdown_settle = Duration::from_millis(50);
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = 2;
    config
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_store_holds_the_rows_the_door_answered() {
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let (store, workers) = (controller.store(), controller.workers());
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(30), readiness.wait_for(State::Leader)).await,
            Ok(Some(State::Leader)),
            "the lone replica leads within 30 s"
        );
        let control = addresses.of(Scope::Control).expect("the control listener");
        let gateways = addresses.of(Scope::Gateway).expect("the gateway listener");
        assert_eq!(
            word_within(control, ServingStatus::Serving, Duration::from_secs(10)).await,
            ServingStatus::Serving
        );
        assert_eq!(word(gateways).await, ServingStatus::NotServing);
        let mut operator = client(control).await;

        let mut gateway = client(gateways).await;
        let denied = gateway
            .register_worker(stated(ask(spec("http://127.0.0.1:9/a"), Mode::Add)))
            .await
            .expect_err("not a call of the gateway scope");
        assert_eq!(denied.code(), Code::PermissionDenied);
        assert_eq!(store.epoch(), 0);

        let checked = operator
            .register_worker(stated(ask(spec("http://127.0.0.1:9/a"), Mode::Add)))
            .await
            .expect("registered")
            .into_inner();
        let mut stating = unchecked("http://127.0.0.1:9/b");
        stating.demand_facts = Some({
            let mut demand_facts = proto::DemandFacts::default();
            demand_facts.runtime = 7;
            demand_facts.references = true;
            demand_facts.host_pipeline = false;
            demand_facts.window = 32_768;
            demand_facts.decoding = 3;
            demand_facts
        });
        stating.vision = Some(false);
        stating.encode = Some({
            let mut encode_offer = proto::EncodeOffer::default();
            encode_offer.handoff = proto::EncodeHandoff::Push as i32;
            encode_offer.producer = true;
            encode_offer.consumer = false;
            encode_offer.connector = "connector-a".to_owned();
            encode_offer.references = false;
            encode_offer.contract = String::new();
            encode_offer
        });
        stating.priority = Some(-5);
        stating.drain_settle_secs = Some(45);
        let block = stating.demand_facts;
        let offer = stating.encode.clone();
        let mut waited = ask(stating, Mode::Add);
        waited.wait_ready = true;
        let unchecked = operator
            .register_worker(stated(waited))
            .await
            .expect("registered")
            .into_inner();

        // The zip relies on snapshot order by registration key.
        let cut = workers.checkpoint(&store);
        let (epoch, rows) = (cut.epoch, cut.rows);
        assert_eq!(epoch, unchecked.membership_epoch);
        let told = [row_of(&checked), row_of(&unchecked)];
        assert_eq!(rows.len(), 2);
        for (stored, told) in rows.iter().zip(&told) {
            assert_eq!(
                (
                    stored.id.0,
                    stored.facts.key.as_str(),
                    stored.facts.incarnation,
                    stored.revision,
                    stored.facts.health.probes
                ),
                (
                    told.id,
                    told.url.as_str(),
                    told.incarnation,
                    told.revision,
                    !told.health_policy.is_some_and(|policy| policy.disabled)
                )
            );
            let facts = Some(&stored.facts);
            let read = workers.read_row(stored.id);
            assert_eq!(read.as_ref().map(|row| &row.facts), facts, "by id");
        }
        assert_eq!(
            rows.iter().map(|row| row.status).collect::<Vec<_>>(),
            [WorkerStatus::Pending, WorkerStatus::Ready]
        );
        assert_eq!(told.each_ref().map(|told| told.demand_facts), [None, block]);
        let held = |row: &WorkerRow| {
            let held = row.facts.demand_facts;
            let media = (held.references, held.host_pipeline);
            (held.runtime, media, held.window, held.decoding)
        };
        assert_eq!(held(&rows[0]), (0, (false, false), 0, 0));
        assert_eq!(held(&rows[1]), (7, (true, false), 32_768, 3));
        assert_eq!(told.each_ref().map(|told| told.vision), [true, false]);
        assert_eq!([rows[0].facts.vision, rows[1].facts.vision], [true, false]);
        assert_eq!(
            told.each_ref().map(|told| told.encode.clone()),
            [None, offer]
        );
        let end = |row: &WorkerRow| {
            let offer = &row.facts.encode;
            (offer.producer, offer.connector.clone())
        };
        assert_eq!(end(&rows[0]), (false, None));
        assert_eq!(end(&rows[1]), (true, Some("connector-a".to_owned())));
        let numbers = told
            .each_ref()
            .map(|told| (told.priority, told.drain_settle_secs));
        assert_eq!(numbers, [(0, None), (-5, Some(45))]);
        let kept = |row: &WorkerRow| (row.facts.priority, row.facts.drain_settle_secs);
        assert_eq!([kept(&rows[0]), kept(&rows[1])], numbers);

        let mut ranked = spec("http://127.0.0.1:9/c");
        ranked.dp_size = 2;
        let ranks = operator
            .register_worker(stated(ask(ranked, Mode::Add)))
            .await
            .expect("registered")
            .into_inner();
        let Some(Event::Ranks(answer)) = ranks.event else {
            panic!("no ranks in {ranks:?}");
        };
        assert_eq!(answer.rows.len(), 2);
        let cut = workers.checkpoint(&store).rows;
        for rank in 0..2 {
            let url = format!("http://127.0.0.1:9/c@{rank}");
            let id = workers.read_row_under(&url).map(|row| row.id);
            assert!(id.is_some(), "{url}");
            let told = cut.iter().any(|row| Some(row.id) == id);
            assert!(told, "{url}: the store tells the row");
        }

        let mut removal = proto::DeregisterWorkerRequest::default();
        removal.worker_id = told[0].id;
        removal.revision = told[0].revision;
        removal.drain = false;
        let removed = operator
            .deregister_worker(stated(removal))
            .await
            .expect("removed")
            .into_inner();
        assert_eq!(workers.read_row_under("http://127.0.0.1:9/a"), None);
        assert_eq!(store.epoch(), removed.membership_epoch);

        stop.send(()).expect("the serve still runs");
    };
    let (served, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(120), async {
        tokio::join!(serve, case)
    }))
    .await
    .expect("the case and the drain end within 120 s");
    served.expect("a clean drain");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_control_listener_its_operator_did_not_name_takes_no_registration() {
    let controller = Controller::bind(config()).await.expect("bind");
    let addresses = controller.addresses();
    let store = controller.store();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(30), readiness.wait_for(State::Leader)).await,
            Ok(Some(State::Leader)),
            "the lone replica leads within 30 s"
        );
        let control = addresses.of(Scope::Control).expect("the control listener");
        let refused = client(control)
            .await
            .register_worker(stated(ask(spec("http://127.0.0.1:9/a"), Mode::Add)))
            .await
            .expect_err("the listener takes no identity as told");
        assert_eq!(refused.code(), Code::Unauthenticated);
        assert_eq!(store.epoch(), 0);
        assert_eq!(
            word_within(control, ServingStatus::Serving, Duration::from_secs(1)).await,
            ServingStatus::NotServing
        );

        stop.send(()).expect("the serve still runs");
    };
    let (served, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(120), async {
        tokio::join!(serve, case)
    }))
    .await
    .expect("the case and the drain end within 120 s");
    served.expect("a clean drain");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_registered_worker_is_ready_after_its_first_passing_check() {
    let mut controller = Controller::bind(config()).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let (store, workers) = (controller.store(), controller.workers());
    let mut readiness = controller.readiness();
    let (engine, _engine_stop) = mock_engine().await;
    let engine_url = format!("grpc://{engine}");

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(shutdown::requested(stopped));
    let case = async {
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(30), readiness.wait_for(State::Leader)).await,
            Ok(Some(State::Leader)),
            "the lone replica leads within 30 s"
        );
        let control = addresses.of(Scope::Control).expect("the control listener");
        let gateways = addresses.of(Scope::Gateway).expect("the gateway listener");
        assert_eq!(
            word_within(control, ServingStatus::Serving, Duration::from_secs(10)).await,
            ServingStatus::Serving
        );

        let mut gateway = client(gateways).await;
        let mut watch = gateway
            .watch_workers(stated(proto::WatchWorkersRequest::default()))
            .await
            .expect("the watch opens")
            .into_inner();
        let initial = tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("initial snapshot within 5 s")
            .expect("stream ok")
            .expect("initial event");
        assert!(matches!(initial.event, Some(Event::Snapshot(_))));

        let mut operator = client(control).await;
        let told = operator
            .register_worker(stated(ask(spec(&engine_url), Mode::Add)))
            .await
            .expect("registered")
            .into_inner();
        let row = row_of(&told);
        let policy = row.health_policy.expect("default health policy");
        assert!(!policy.disabled);
        assert_eq!(policy.check_interval_ms, 60_000);
        assert_eq!(policy.success_threshold, 2);
        assert_eq!(row.status, proto::WorkerStatus::Pending as i32);

        // Wait far less than the 60 s probe interval for the single initial check to ready it.
        let became_ready = tokio::time::timeout(Duration::from_secs(5), async {
            while let Some(event) = watch.message().await.expect("watch ok") {
                if let Some(Event::Status(changed)) = event.event {
                    if changed.worker_id == row.id
                        && changed.new == proto::WorkerStatus::Ready as i32
                    {
                        return changed;
                    }
                }
            }
            panic!("watch closed before worker became ready");
        })
        .await
        .expect("registered worker did not become ready after its first passing check within 5 s");
        assert_eq!(became_ready.old, proto::WorkerStatus::Pending as i32);
        assert_eq!(
            workers.read_row_under(&engine_url).map(|r| r.status),
            Some(WorkerStatus::Ready)
        );
        let cut = workers.checkpoint(&store);
        assert_eq!(
            cut.rows
                .iter()
                .find(|r| r.facts.key == engine_url)
                .map(|r| r.status),
            Some(WorkerStatus::Ready)
        );

        let (status, scrape) = http_get(addresses.admin, "/metrics")
            .await
            .expect("admin metrics");
        assert_eq!(status, 200);
        assert_eq!(
            counter(
                &scrape,
                "smg_worker_health_checks_total{worker_type=\"regular\",result=\"success\"}"
            ),
            Some(1),
            "ready after one passing health check"
        );

        let mut removal = proto::DeregisterWorkerRequest::default();
        removal.worker_id = row.id;
        removal.revision = row.revision;
        removal.drain = false;
        operator
            .deregister_worker(stated(removal))
            .await
            .expect("deregistered");
        assert_eq!(workers.read_row_under(&engine_url), None);

        stop.send(()).expect("the serve still runs");
    };
    let (served, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(120), async {
        tokio::join!(serve, case)
    }))
    .await
    .expect("the case and the drain end within 120 s");
    served.expect("a clean drain");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_served_controller_auto_removes_a_draining_worker_after_its_last_lease_ends() {
    let mut cfg = config();
    cfg.decide_shards = 1;
    let mut controller = Controller::bind(cfg).await.expect("bind");
    for name in ["gateway", "control"] {
        controller
            .identity_as_told(name)
            .expect("a listener of the configuration");
    }
    let addresses = controller.addresses();
    let (store, workers) = (controller.store(), controller.workers());
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let case = async {
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(30), readiness.wait_for(State::Leader)).await,
            Ok(Some(State::Leader)),
            "the lone replica leads within 30 s"
        );
        let control = addresses.of(Scope::Control).expect("control");
        let gateway_addr = addresses.of(Scope::Gateway).expect("gateway");
        let mut operator = client(control).await;
        let mut gateway = client(gateway_addr).await;

        let url = "http://127.0.0.1:9/drain-auto";
        let mut spec = unchecked(url);
        spec.drain_settle_secs = Some(60);
        let mut add = ask(spec, Mode::Add);
        add.wait_ready = true;
        let registered = row_of(
            &operator
                .register_worker(stated(add))
                .await
                .expect("registered")
                .into_inner(),
        );
        let mut watch = gateway
            .watch_workers(stated(proto::WatchWorkersRequest::default()))
            .await
            .expect("watch")
            .into_inner();
        let snapshot = tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("snapshot arrives")
            .expect("stream ok")
            .expect("snapshot event");
        assert!(matches!(snapshot.event, Some(Event::Snapshot(_))));
        assert!(
            snapshot.acquired_at_micros != 0 && !snapshot.acquired_by.is_empty(),
            "leader snapshot must carry its take: {snapshot:?}"
        );

        let at = Instant::now();
        let id = WorkerId(registered.id);
        let lease_id = LeaseId(1);
        let mut lease = TrackedLease::default();
        lease.id = lease_id;
        lease.side = Side::Single;
        lease.booked = id;
        lease.generation = 1;
        store
            .issue(LeaseRecord {
                lease,
                gateway: GatewayId(1),
                request: 1,
                target: id,
                picked: PickRecord::default(),
                decode: None,
                untold: true,
                term: store.term(),
                issued_at: at,
                dispatch_deadline: at + Duration::from_secs(30),
                state: LeaseState::ISSUED,
            })
            .expect("active lease filed");

        let mut drain = proto::DeregisterWorkerRequest::default();
        drain.worker_id = registered.id;
        drain.revision = registered.revision;
        drain.drain = true;
        let draining = operator
            .deregister_worker(stated(drain))
            .await
            .expect("draining")
            .into_inner();
        assert!(matches!(draining.event, Some(Event::Status(_))));

        let watched_status = tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("status arrives")
            .expect("stream ok")
            .expect("status event");
        assert_eq!(
            (
                watched_status.seq,
                watched_status.term,
                watched_status.membership_epoch,
                &watched_status.event,
            ),
            (
                draining.seq,
                draining.term,
                draining.membership_epoch,
                &draining.event,
            ),
            "watched status must match the deregister reply"
        );
        assert_eq!(
            (
                watched_status.acquired_at_micros,
                watched_status.acquired_by.as_str(),
            ),
            (snapshot.acquired_at_micros, snapshot.acquired_by.as_str()),
            "watched status must carry the leader take"
        );
        assert_eq!(
            (draining.acquired_at_micros, draining.acquired_by.as_str()),
            (0, ""),
            "deregister reply leaves take fields unset"
        );

        let mut outcome = Outcome::reported(200, TransportClass::Ok);
        outcome.served = id;
        assert!(store.completed(GatewayId(1), lease_id, &outcome));

        let watched_removed = tokio::time::timeout(Duration::from_secs(5), watch.message())
            .await
            .expect("auto-removal arrives after last Completed")
            .expect("stream ok")
            .expect("removed event");
        assert!(
            matches!(
                watched_removed.event,
                Some(Event::Removed(ref removed))
                    if removed.worker_id == registered.id && removed.draining
            ),
            "expected Removed(draining=true), got {watched_removed:?}"
        );
        assert_eq!(
            (
                watched_removed.acquired_at_micros,
                watched_removed.acquired_by.as_str(),
            ),
            (snapshot.acquired_at_micros, snapshot.acquired_by.as_str()),
            "watched auto-removal must carry the leader take"
        );
        assert_eq!(workers.read_row_under(url), None);

        stop.send(()).expect("the serve still runs");
    };
    let (served, ()) = Box::pin(tokio::time::timeout(Duration::from_secs(60), async {
        tokio::join!(serve, case)
    }))
    .await
    .expect("the case ends within 60 s");
    served.expect("a clean shutdown");
}
