//! The fleet's failover end to end: two controllers as processes of their
//! own over one lease file, mock engines, and the reference client as the
//! gateway. The standby follows its leader's log. The leader is killed
//! between two asks of the gateway's traffic, its lease unreleased; the
//! standby takes the lease when the dead leader's hold of it runs out, and
//! the gateway that turns to it is answered under a higher term, each
//! routing key on the worker the dead leader named, by a controller that
//! polls the engines itself.
//!
//! What crosses the take is what a standby applies: the fleet's rows, under
//! the ids the leader gave them, their loads, and the leader's document.
//! Each replica reads a spec file of its own, and both files change once
//! the fleet has registered, each to another document. The standby follows
//! its leader's and applies no file while it follows. Promoted, it reads
//! its own file as a leader does, and applies it as the generation after
//! its leader's. The reference client's handle lists no lease and no pin,
//! so the first case asks keys the ring places and gives each lease up as
//! it goes. A link's single leases and its sessions' pins cross a take by
//! the pages of its hello: the last two cases.
//!
//! The traffic runs until the standby reads synced and has applied, on two
//! readings a poll apart, a frame younger than the fleet's last
//! registration: frames are applied in the log's order, so the fleet's rows
//! stand behind them.
//!
//! A gateway's watch at the standby then reads those rows. The standby ends
//! it once its sync with the killed leader has lapsed, and the gateway
//! opens it again from its place. The promoted standby tells that watch its
//! own registration.
//!
//! The standby listens at a second loopback address, which a Linux host
//! answers with no alias made. Another host that does not answer it skips each
//! case ([`loopback_alias`]). The pair's replication
//! port is one of the pairs' own numbers ([`pair::ports`]): the leader's
//! own bind takes it, where nothing holds it on the standby's address
//! ([`pair::free`]).
//!
//! Each pair's lease file stands in a folder of its own, in memory where
//! the host has a place for one (`replicas::lease_dir`). A renewal and a
//! take are synced writes, and a sync that the host's disk holds counts on
//! the election's clock: these cases hold what crosses a take, not a
//! disk's speed.
#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "this binary serves mock engines and waits by its own bound; the process's CPU time is the load path's"
)]
#[path = "../common/engines.rs"]
mod engines;
#[path = "../common/loopback_alias.rs"]
mod loopback_alias;
#[expect(dead_code, reason = "this binary reads no resident size")]
#[path = "../common/net.rs"]
mod net;
#[path = "../common/pair.rs"]
mod pair;
#[path = "failover/rate_limits.rs"]
mod rate_limits;
#[expect(
    dead_code,
    reason = "this binary starts a pair over a lease file and kills its leader; the election's record and the other starts are the replicas cases'"
)]
#[path = "../common/replicas.rs"]
mod replicas;
mod tls;

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    io::ErrorKind,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    path::Path,
    time::{Duration, Instant},
};

use engines::{eventually, mock_engine};
use openai_protocol::worker::RuntimeType;
use replicas::{Lease, Replica, ROOM};
use smg_grand_central::service::{
    client::{self, Answer, Client, Link},
    elector::ElectionSettings,
    proto::{
        self, decision::Outcome, gateway_frame, grand_central_client::GrandCentralClient,
        identity::Form, register_worker_request::Mode, released, snapshot_request::Slice,
        worker_event::Event, DecideRequest, Decision, Identity, Released, RequestFacts,
    },
};
use tonic::{
    metadata::AsciiMetadataValue,
    transport::{Channel, Endpoint},
    Code, Request, Status, Streaming,
};

const MODEL: &str = "fleet-model";

const GATEWAY: &str = "fleet-gateway";

const OPERATOR: &str = "fleet-operator";

const ENGINES: usize = 3;

const KEYS: u64 = 64;

const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
const LEADER_ID: &str = "fleet-leader";

const POLL: Duration = Duration::from_secs(1);

const PACE: Duration = Duration::from_millis(25);

const FOLLOWING: &str = "following the leader's log";

/// What a leader logs when a renewal of its lease lands past its renew
/// deadline: nobody led from that deadline until the renewal landed.
const FENCED: &str = "a renewal landed on a fence that had closed; nobody leads from the renew deadline until a renewal under the deadline lands";

const CUT_OFF: &str = "this replica does not lead and is not synced with a leader's log";

const SYNCED: &str = "smg_grand_central_replication_synced";
const LAG: &str = "smg_grand_central_replication_lag_seconds";

const DIFFERS: &str = "this replica's spec file differs from the spec its leader runs";
const FILE_DIFFERS: &str = "smg_grand_central_spec_file_differs";

const DOCUMENT: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\n";

const CHANGED: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n  - match: { model: \"*\" }\n    profile: default\n";

const OWN: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n  - match: { model: fleet-model }\n    profile: default\n  - match: { model: \"*\" }\n    profile: default\n";

fn stating<T>(message: T) -> Request<T> {
    let mut call = Request::new(message);
    call.metadata_mut()
        .insert("x-smg-principal", AsciiMetadataValue::from_static(OPERATOR));
    call
}

async fn through_the_door(
    door: &mut GrandCentralClient<Channel>,
    engine: SocketAddr,
) -> Result<u64, String> {
    through_the_door_as(door, engine, proto::Role::Single).await
}

async fn through_the_door_as(
    door: &mut GrandCentralClient<Channel>,
    engine: SocketAddr,
    role: proto::Role,
) -> Result<u64, String> {
    let mut ask = proto::RegisterWorkerRequest::default();
    ask.spec = Some({
        let mut worker_spec = proto::WorkerSpec::default();
        worker_spec.url = format!("http://{engine}");
        worker_spec.wire = proto::WireMode::Grpc.into();
        worker_spec.role = role.into();
        RuntimeType::Vllm
            .as_str()
            .clone_into(&mut worker_spec.runtime);
        worker_spec.models = vec![MODEL.to_owned()];
        worker_spec.health_policy = Some({
            let mut health_policy = proto::HealthPolicy::default();
            health_policy.disabled = true;
            health_policy
        });
        worker_spec
    });
    ask.mode = Mode::Add.into();
    ask.wait_ready = false;
    let asked = Instant::now();
    loop {
        match door.register_worker(stating(ask.clone())).await {
            Ok(event) => {
                return match event.into_inner().event {
                    Some(Event::Registered(row)) => Ok(row.id),
                    other => Err(format!("the door answered a registration with {other:?}")),
                };
            }
            Err(_) if asked.elapsed() < ROOM => tokio::time::sleep(PACE).await,
            Err(status) => return Err(format!("the door took no registration: {status}")),
        }
    }
}

async fn first_document(
    door: &mut GrandCentralClient<Channel>,
) -> Result<proto::PolicySpecDocument, String> {
    let asked = Instant::now();
    loop {
        match document(door).await {
            Err(_) if asked.elapsed() < ROOM => tokio::time::sleep(PACE).await,
            held => return held,
        }
    }
}

async fn document(
    door: &mut GrandCentralClient<Channel>,
) -> Result<proto::PolicySpecDocument, String> {
    door.get_policy_spec(stating(proto::GetPolicySpecRequest::default()))
        .await
        .map(tonic::Response::into_inner)
        .map_err(|status| format!("the door answered no document: {status}"))
}

async fn session_at(replica: &Replica) -> Result<Client, String> {
    session_within(replica, ROOM).await
}

/// A standby takes a dead leader's lease only once the record stood unchanged for the lease's
/// duration by its own clock, so the wait adds that duration to the room.
async fn session_behind_a_kill(
    replica: &Replica,
    timings: ElectionSettings,
) -> Result<Client, String> {
    session_within(replica, timings.duration + ROOM).await
}

async fn session_within(replica: &Replica, wait: Duration) -> Result<Client, String> {
    let asked = Instant::now();
    loop {
        match Client::connect(&format!("http://{}", replica.gateway), GATEWAY).await {
            Ok(client) => return Ok(client),
            Err(_) if asked.elapsed() < wait => tokio::time::sleep(PACE).await,
            Err(refused) => {
                return Err(format!(
                    "{} does not lead inside the wait of {wait:?}: {refused}: {}",
                    replica.id,
                    replica.log()
                ))
            }
        }
    }
}

fn dialed(replica: &Replica) -> Endpoint {
    Endpoint::from_shared(format!("http://{}", replica.gateway)).expect("a URI")
}

async fn leases(door: &mut GrandCentralClient<Channel>) -> Result<Vec<proto::LeaseRow>, String> {
    let mut asked = proto::SnapshotRequest::default();
    asked.slices = vec![Slice::Leases.into()];
    door.get_snapshot(stating(asked))
        .await
        .map(|told| told.into_inner().leases)
        .map_err(|status| format!("the door answered no snapshot: {status}"))
}

fn ended(error: &client::Error) -> bool {
    matches!(error, client::Error::Status(status) if status.code() == Code::Aborted)
}

/// A leader whose renewal lands past its renew deadline answers that it does not lead, and a
/// renewal that took the deadline whole ends the session; the case asks again or opens the session
/// again inside the room.
async fn placed(gateway: &mut Client, replica: &Replica, key: u64, n: u64) -> Result<u64, String> {
    let mut ask = DecideRequest::default();
    ask.request_id = format!("ask-{n}").into_bytes();
    ask.facts = Some({
        let mut request_facts = RequestFacts::default();
        MODEL.clone_into(&mut request_facts.model);
        request_facts.seed = n;
        request_facts.budget_micros = 5_000_000;
        request_facts.session_key = Some({
            let mut identity = Identity::default();
            identity.form = Some(Form::Hash(key));
            identity
        });
        request_facts
    });
    ask.constraints = None;
    ask.again = false;
    let began = Instant::now();
    let answer = loop {
        match gateway.decide(ask.clone()).await {
            Ok(Answer::Busy(busy))
                if busy.reason() == proto::busy::Reason::NotLeader && began.elapsed() < ROOM =>
            {
                tokio::time::sleep(PACE).await;
            }
            answer => break answer.map_err(|error| format!("no answer: {error}"))?,
        }
    };
    let Answer::Decision(
        Decision {
            leases,
            outcome: Some(Outcome::Pick(pick)),
            ..
        },
        _,
    ) = &answer
    else {
        return Err(format!("no pick: {answer:?}"));
    };
    let worker = pick.targets.first().ok_or("a pick with no target")?.id;
    for lease in leases {
        let released = {
            let mut built = Released::default();
            built.what = Some(released::What::LeaseId(lease.id));
            built.reason = released::Reason::ClientGone.into();
            built
        };
        let reported = match gateway.released(released).await {
            Err(error) if ended(&error) => {
                *gateway = session_at(replica).await?;
                gateway.released(released).await
            }
            reported => reported,
        };
        reported.map_err(|error| format!("a lease is not given up: {error}"))?;
    }
    Ok(worker)
}

async fn series(replica: &Replica, name: &str) -> Result<f64, String> {
    let (status, page) = net::http_get(replica.admin, "/metrics").await?;
    if status != 200 {
        return Err(format!("the metrics page answered {status}"));
    }
    page.lines()
        .find(|line| {
            line.strip_prefix(name)
                .is_some_and(|rest| rest.starts_with([' ', '{']))
        })
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| format!("no series {name} on the metrics page"))
}

async fn reads(replica: &Replica, name: &str, value: f64) -> bool {
    let asked = Instant::now();
    loop {
        let read = series(replica, name).await;
        if read.is_ok_and(|read| read == value) {
            return true;
        }
        if asked.elapsed() >= ROOM {
            return false;
        }
        tokio::time::sleep(PACE).await;
    }
}

fn warned(replica: &Replica, message: &str) -> bool {
    replica
        .log()
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .any(|entry| entry["level"] == "WARN" && entry["fields"]["message"] == message)
}

async fn applied_since(standby: &Replica, since: Instant) -> Result<bool, String> {
    let synced = series(standby, SYNCED).await? > 0.5;
    let age = Duration::try_from_secs_f64(series(standby, LAG).await?)
        .map_err(|error| format!("the lag is no age: {error}"))?;
    Ok(synced && age < since.elapsed())
}

async fn told(watch: &mut Streaming<proto::WorkerEvent>) -> Result<proto::WorkerEvent, Status> {
    tokio::time::timeout(ROOM, watch.message())
        .await
        .expect("an event inside the room")
        .map(|event| event.expect("an event, not the stream's end"))
}

fn polls(engine: SocketAddr) -> usize {
    mock_worker::overrides::for_port(engine.port()).loads_polls()
}

fn flags(spec: &Path) -> [&OsStr; 6] {
    [
        OsStr::new("--spec-file"),
        spec.as_os_str(),
        OsStr::new("--identity-as-told"),
        OsStr::new("control,replication"),
        OsStr::new("--load-monitor-interval"),
        OsStr::new("1"),
    ]
}

const NUMBERS: usize = 16;

/// The leader's bind takes the number; a start whose number is held on the standby's address goes
/// on to the next.
fn first_of_the_pair(lease: &Path, flags: &[&OsStr]) -> (Replica, u16) {
    first_under(ElectionSettings::default(), lease, flags)
}

/// The slower timing the controller's own help names for a lease file on a busy volume: a lease of
/// 15 s, a renew deadline of 10 s and a renewal every 2 s.
fn slower() -> ElectionSettings {
    let mut timings = ElectionSettings::default();
    timings.duration = Duration::from_secs(15);
    timings.renew_deadline = Duration::from_secs(10);
    timings.renew_period = Duration::from_secs(2);
    timings
}

fn first_under(timings: ElectionSettings, lease: &Path, flags: &[&OsStr]) -> (Replica, u16) {
    let mut started = Err("no number was tried".to_owned());
    for port in pair::ports(LEADER).take(NUMBERS) {
        started = Replica::start_on(
            LEADER_ID,
            (LEADER, port),
            Lease::File(lease),
            timings,
            flags,
        )
        .and_then(|leader| {
            if pair::free(STANDBY, port).expect("the look's bind") {
                Ok((leader, port))
            } else {
                Err(format!("{port} is held on the standby's address"))
            }
        });
        if started.is_ok() {
            break;
        }
    }
    started.expect("the leader starts on a number of the pairs' own")
}

const CASE: Duration = Duration::from_secs(180);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_killed_leaders_standby_answers_each_routing_key_on_its_worker() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_killed_leaders_standby_answers_each_routing_key_on_its_worker",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, DOCUMENT).expect("the leader's file");
        let flags = flags(&spec);
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, DOCUMENT).expect("the standby's file");
        let following = self::flags(&own);

        let (mut leader, port) = first_under(slower(), &lease, &flags);
        let mut gateway = session_at(&leader).await.expect("the first replica leads");
        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &following,
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );

        let mut engines = Vec::with_capacity(ENGINES);
        let mut served = Vec::with_capacity(ENGINES);
        for _ in 0..ENGINES {
            let (engine, stop) = mock_engine(1).await.expect("a mock engine");
            engines.push(engine);
            served.push(stop);
        }
        let channel = Channel::from_shared(format!("http://{}", leader.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        let mut workers = Vec::with_capacity(ENGINES);
        for engine in &engines {
            let worker = through_the_door(&mut door, *engine)
                .await
                .expect("the door takes a worker");
            workers.push(worker);
        }

        std::fs::write(&own, OWN).expect("the standby's file");
        std::fs::write(&spec, CHANGED).expect("the leader's file");
        let changed = Instant::now();
        loop {
            let held = first_document(&mut door)
                .await
                .expect("the leader answers its document");
            if held.generation == 2 {
                assert_eq!(held.document, CHANGED.as_bytes());
                break;
            }
            assert!(
                changed.elapsed() < ROOM,
                "the leader applies its changed file inside the room: it runs generation {}",
                held.generation
            );
            tokio::time::sleep(PACE).await;
        }
        let registered = Instant::now();

        let mut asked = 0;
        let whole = Instant::now();
        loop {
            let mut named = HashSet::new();
            for key in 1..=KEYS {
                asked += 1;
                if let Ok(worker) = placed(&mut gateway, &leader, key, asked).await {
                    named.insert(worker);
                }
                if whole.elapsed() >= ROOM {
                    break;
                }
            }
            if workers.iter().all(|worker| named.contains(worker)) {
                break;
            }
            assert!(
                whole.elapsed() < ROOM,
                "a round of the keys names every engine of the fleet inside the room: {named:?}"
            );
            tokio::time::sleep(PACE).await;
        }

        let mut homes = HashMap::new();
        let mut read = Vec::new();
        while read.len() < 2 {
            for key in 1..=KEYS {
                asked += 1;
                let worker = placed(&mut gateway, &leader, key, asked)
                    .await
                    .expect("the leader answers a key over its fleet");
                assert!(
                    workers.contains(&worker),
                    "a pick names a worker of the fleet"
                );
                assert_eq!(
                    *homes.entry(key).or_insert(worker),
                    worker,
                    "a routing key returns to its worker"
                );
            }
            let since = read.last().copied().unwrap_or(registered);
            if since.elapsed() >= POLL
                && applied_since(&standby, since)
                    .await
                    .expect("the standby's metrics page")
            {
                read.push(Instant::now());
            }
            assert!(
                registered.elapsed() < ROOM,
                "the standby reads synced behind the fleet's registration inside the room"
            );
        }
        let places: HashSet<_> = homes.values().collect();
        assert!(
            places.len() > 1,
            "the ring spreads the keys over the fleet: {places:?}"
        );

        let led = gateway.term_floor();

        let channel = Channel::from_shared(format!("http://{}", standby.gateway))
            .expect("a uri")
            .connect()
            .await
            .expect("the standby's gateway listener accepts");
        let mut watcher = GrandCentralClient::new(channel);
        let watch_after = |(resume_seq, resume_term): (u64, u64)| {
            let mut watch = Request::new({
                let mut watch_workers_request = proto::WatchWorkersRequest::default();
                watch_workers_request.resume_seq = resume_seq;
                watch_workers_request.resume_term = resume_term;
                watch_workers_request
            });
            watch
                .metadata_mut()
                .insert("x-smg-principal", AsciiMetadataValue::from_static(GATEWAY));
            watch
        };
        let mut followed = watcher
            .watch_workers(watch_after((0, 0)))
            .await
            .expect("a synced standby serves the watch")
            .into_inner();
        let page = told(&mut followed)
            .await
            .expect("the watch at the standby stands");
        let Some(Event::Snapshot(rows)) = &page.event else {
            panic!("a snapshot first: {page:?}");
        };
        let held: HashSet<u64> = rows.workers.iter().map(|row| row.id).collect();
        assert_eq!(held, workers.iter().copied().collect::<HashSet<u64>>());
        assert!(rows.last && (1..=led).contains(&page.term), "{page:?}");

        leader.kill().expect("the kill");
        leader.exited().expect("a killed leader is gone");
        asked += 1;
        let unanswered = placed(&mut gateway, &leader, 1, asked).await;
        assert!(
            unanswered.is_err(),
            "a dead leader answers no ask: {unanswered:?}"
        );

        // The standby takes the lease when the dead leader's hold of it runs out, which is the
        // slower timing's 15 s lease.
        let mut gateway = session_behind_a_kill(&standby, slower())
            .await
            .expect("the standby leads once the dead leader's hold runs out");
        assert_eq!(gateway.welcome().controller_id, "fleet-standby");
        assert!(
            gateway.term_floor() > led,
            "a promoted standby answers under a term above its leader's"
        );

        let worker = placed(&mut gateway, &standby, 1, asked)
            .await
            .expect("the promoted standby answers the ask the kill left unanswered");
        assert_eq!(
            worker, homes[&1],
            "a routing key keeps its worker when its leader is killed"
        );
        for key in 1..=KEYS {
            asked += 1;
            let worker = placed(&mut gateway, &standby, key, asked)
                .await
                .expect("the promoted standby answers a key over its leader's fleet");
            assert_eq!(
                worker, homes[&key],
                "a routing key keeps its worker when its leader is killed"
            );
        }

        let channel = Channel::from_shared(format!("http://{}", standby.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the promoted standby's control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        let promoted = Instant::now();
        loop {
            let held = document(&mut door)
                .await
                .expect("the promoted standby answers its document");
            if held.generation == 3 {
                assert_eq!(held.document, OWN.as_bytes());
                break;
            }
            assert_eq!(
                (held.generation, held.document.as_slice()),
                (2, CHANGED.as_bytes()),
                "ahead of its own file's turn a promoted standby runs the document its leader applied"
            );
            assert!(
                promoted.elapsed() < ROOM,
                "a promoted standby reads its own file inside the room"
            );
            tokio::time::sleep(PACE).await;
        }

        // The promoted standby polls the engines itself: no other
        // controller is left to.
        let before: Vec<usize> = engines.iter().map(|engine| polls(*engine)).collect();
        let polled = eventually(ROOM, || {
            engines
                .iter()
                .zip(&before)
                .all(|(engine, before)| polls(*engine) >= before + 2)
        })
        .await;
        assert!(
            polled,
            "a promoted standby's own load monitor polls every engine"
        );

        // A standby cut off from its leader ends its watches; a watch that found the take's fence
        // leading first stood through, and a promoted standby whose renewal lands late also ends
        // its watches.
        let (engine, stop) = mock_engine(1).await.expect("a mock engine");
        served.push(stop);
        let late = through_the_door(&mut door, engine)
            .await
            .expect("the promoted standby's door takes a worker");
        let (mut place, mut opened_again) = ((page.seq, page.term), false);
        loop {
            match told(&mut followed).await {
                Ok(event) => {
                    place = (event.seq, event.term);
                    if matches!(&event.event, Some(Event::Registered(row)) if row.id == late) {
                        assert_eq!(event.term, gateway.term_floor());
                        break;
                    }
                }
                Err(ended) if ended.code() == Code::Unavailable && !opened_again => {
                    assert_eq!(ended.message(), CUT_OFF);
                    opened_again = true;
                    match watcher.watch_workers(watch_after(place)).await {
                        Ok(opened) => followed = opened.into_inner(),
                        Err(refused) => {
                            assert!(
                                standby.logs(|replica| replica.logged(FENCED)).await,
                                "a promoted standby refuses a watch where it fenced itself: {refused}"
                            );
                            break;
                        }
                    }
                }
                Err(ended) => {
                    assert!(
                        ended.code() == Code::Aborted
                            && standby.logs(|replica| replica.logged(FENCED)).await,
                        "a watch at a promoted standby ends where that replica fenced itself: {ended}"
                    );
                    break;
                }
            }
        }

        standby.terminate().expect("the stop's signal");
        let stopped = standby.exited().expect("the promoted standby stops");
        assert!(stopped.success(), "a clean stop: {stopped}");
        drop(served);
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_that_starts_over_another_document_follows_its_leader_and_reports_it() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_replica_that_starts_over_another_document_follows_its_leader_and_reports_it",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, DOCUMENT).expect("the leader's file");
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, OWN).expect("the standby's file");
        let (mut leader, port) = first_of_the_pair(&lease, &flags(&spec));
        let gateway = session_at(&leader).await.expect("the first replica leads");
        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            ElectionSettings::default(),
            &flags(&own),
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );

        let started = Instant::now();
        let mut read = Vec::new();
        while read.len() < 2 {
            let since = read.last().copied().unwrap_or(started);
            if since.elapsed() >= POLL
                && applied_since(&standby, since)
                    .await
                    .expect("the standby's metrics page")
            {
                read.push(Instant::now());
            }
            assert!(
                started.elapsed() < ROOM,
                "a standby that read another document at its start follows its leader inside the room: {}",
                standby.log()
            );
            tokio::time::sleep(PACE).await;
        }

        let channel = Channel::from_shared(format!("http://{}", standby.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the standby's control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        let held = first_document(&mut door)
            .await
            .expect("the standby answers its document");
        assert_eq!(
            (held.generation, held.document.as_slice()),
            (1, DOCUMENT.as_bytes()),
            "a standby runs its leader's document"
        );
        assert!(
            standby.logs(|replica| warned(replica, DIFFERS)).await,
            "a synced standby warns of a file that differs from its leader's spec: {}",
            standby.log()
        );
        assert!(
            reads(&standby, FILE_DIFFERS, 1.0).await,
            "a synced standby whose file differs reads 1: {:?}",
            series(&standby, FILE_DIFFERS).await
        );

        drop(gateway);
        leader.kill().expect("the kill");
        leader.exited().expect("a killed leader is gone");
        let killed = Instant::now();
        loop {
            let held = document(&mut door)
                .await
                .expect("the standby answers its document");
            if held.generation == 2 {
                assert_eq!(held.document, OWN.as_bytes());
                break;
            }
            assert_eq!(
                (held.generation, held.document.as_slice()),
                (1, DOCUMENT.as_bytes()),
                "ahead of its own file's turn a promoted standby runs the document its leader applied"
            );
            assert!(
                killed.elapsed() < ROOM,
                "a new leader runs what its file says inside the room: {}",
                standby.log()
            );
            tokio::time::sleep(PACE).await;
        }
        assert!(
            reads(&standby, FILE_DIFFERS, 0.0).await,
            "a replica that leads reports no difference, whatever its file holds: {:?}",
            series(&standby, FILE_DIFFERS).await
        );

        standby.terminate().expect("the stop's signal");
        let stopped = standby.exited().expect("the standby stops");
        assert!(stopped.success(), "a clean stop: {stopped}");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_promoted_standby_whose_file_lags_keeps_the_document_it_followed() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_promoted_standby_whose_file_lags_keeps_the_document_it_followed",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, DOCUMENT).expect("the leader's file");
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, DOCUMENT).expect("the standby's file");
        let (mut leader, port) = first_under(slower(), &lease, &flags(&spec));
        let gateway = session_at(&leader).await.expect("the first replica leads");
        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &flags(&own),
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );
        let channel = Channel::from_shared(format!("http://{}", standby.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the standby's control listener accepts");
        let mut door = GrandCentralClient::new(channel);

        std::fs::write(&own, CHANGED).expect("the standby's file");
        tokio::time::sleep(3 * POLL).await;
        for (generation, written) in [(2, CHANGED), (3, OWN)] {
            std::fs::write(&spec, written).expect("the leader's file");
            let changed = Instant::now();
            loop {
                let held = document(&mut door)
                    .await
                    .expect("the standby answers its document");
                if held.generation == generation {
                    assert_eq!(held.document, written.as_bytes());
                    break;
                }
                assert!(
                    changed.elapsed() < ROOM,
                    "the standby follows its leader's changed document inside the room: {}",
                    standby.log()
                );
                tokio::time::sleep(PACE).await;
            }
        }

        drop(gateway);
        leader.kill().expect("the kill");
        leader.exited().expect("a killed leader is gone");
        let gateway = session_behind_a_kill(&standby, slower())
            .await
            .expect("the standby leads inside the room behind the dead leader's hold");
        tokio::time::sleep(3 * POLL).await;
        let held = document(&mut door)
            .await
            .expect("the new leader answers its document");
        assert_eq!(
            (held.generation, held.document.as_slice()),
            (3, OWN.as_bytes()),
            "a mount one step behind brings no older document back at a take"
        );

        drop(gateway);
        standby.terminate().expect("the stop's signal");
        let stopped = standby.exited().expect("the standby stops");
        assert!(stopped.success(), "a clean stop: {stopped}");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_told_to_step_down_hands_its_lease_to_the_standby_at_its_head() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_leader_told_to_step_down_hands_its_lease_to_the_standby_at_its_head",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, DOCUMENT).expect("the leader's file");
        let flags = flags(&spec);
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, DOCUMENT).expect("the standby's file");
        let following = self::flags(&own);

        let (mut leader, port) = first_under(slower(), &lease, &flags);
        let gateway = session_at(&leader).await.expect("the first replica leads");
        let led = gateway.term_floor();
        drop(gateway);
        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &following,
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );

        let (engine, _served) = mock_engine(1).await.expect("a mock engine");
        let channel = Channel::from_shared(format!("http://{}", leader.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        through_the_door(&mut door, engine)
            .await
            .expect("the door takes a worker");
        let registered = Instant::now();
        while !applied_since(&standby, registered)
            .await
            .expect("the standby's metrics page")
        {
            assert!(
                registered.elapsed() < ROOM,
                "the standby applies a frame behind the registration inside the room: {}",
                standby.log()
            );
            tokio::time::sleep(PACE).await;
        }

        let wait = Duration::from_secs(30);
        let asked = Instant::now();
        let mut down = proto::StepDownRequest::default();
        down.successor = String::new();
        down.wait_ms = 30_000;
        let answered = door.step_down(stating(down)).await;
        let answered = answered.expect("the leader steps down");
        assert_eq!(answered.into_inner(), proto::Ack::default());
        assert!(
            asked.elapsed() < wait / 2,
            "the standby at the head met the wait: {:?}",
            asked.elapsed()
        );

        let promoted = session_at(&standby)
            .await
            .expect("the standby leads inside the room");
        assert!(promoted.term_floor() > led, "a take above term {led}");
        let again = door
            .step_down(stating(proto::StepDownRequest::default()))
            .await;
        let refused = again.expect_err("the replica that stepped down does not lead");
        assert_eq!(refused.code(), Code::FailedPrecondition);

        drop(promoted);
        for replica in [&mut leader, &mut standby] {
            replica.terminate().expect("the stop's signal");
            let stopped = replica.exited().expect("the replica stops");
            assert!(stopped.success(), "a clean stop: {stopped}");
        }
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

async fn dispatch(link: &Link, id: &[u8]) -> proto::Lease {
    let mut ask = DecideRequest::default();
    ask.request_id = id.to_vec();
    ask.facts = Some({
        let mut request_facts = RequestFacts::default();
        MODEL.clone_into(&mut request_facts.model);
        request_facts.budget_micros = 5_000_000;
        request_facts
    });
    let (decision, _) = link.ask(ask, ROOM).await.expect("the leader answers");
    assert!(
        matches!(decision.outcome, Some(Outcome::Pick(_))),
        "expected a pick, got {decision:?}"
    );
    let [held]: [proto::Lease; 1] = decision.leases.try_into().expect("one lease for a single");
    link.queue_frame(gateway_frame::Frame::Dispatched({
        let mut dispatched = proto::Dispatched::default();
        dispatched.lease_id = held.id;
        dispatched.target_index = held.target_index;
        dispatched.side = held.side;
        dispatched
    }));
    held
}

async fn wait_for_leases(
    door: &mut GrandCentralClient<Channel>,
    dispatched: usize,
) -> Vec<proto::LeaseRow> {
    tokio::time::timeout(ROOM, async {
        loop {
            let rows = leases(door).await.expect("the leader's leases");
            if rows.len() == dispatched && rows.iter().all(|row| row.dispatched) {
                break rows;
            }
            tokio::time::sleep(PACE).await;
        }
    })
    .await
    .expect("the leader reports the expected number of dispatched leases")
}

async fn in_flight(door: &mut GrandCentralClient<Channel>) -> u32 {
    let mut asked = proto::RegimeRequest::default();
    asked.models = vec![MODEL.to_owned()];
    let mut frames = door
        .watch_regime(stating(asked))
        .await
        .expect("the regime stream opens")
        .into_inner();
    let frame = frames
        .message()
        .await
        .expect("the stream stands")
        .expect("the first frame");
    assert_eq!(
        (frame.model_group.as_str(), frame.healthy_workers),
        (MODEL, 1)
    );
    frame.in_flight
}

async fn step_down(door: &mut GrandCentralClient<Channel>, successor: &str) {
    let mut down = proto::StepDownRequest::default();
    successor.clone_into(&mut down.successor);
    down.wait_ms = 30_000;
    door.step_down(stating(down))
        .await
        .expect("the named standby caught up and the leader stepped down");
}

async fn wait_for_lead(successor: &Replica, term: u64) {
    assert!(
        successor
            .logs(|replica| replica.takes().iter().any(|&took| took > term))
            .await,
        "the standby leads above term {term}: {}",
        successor.log()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_that_retakes_the_lead_counts_no_lease_that_ended_while_it_followed() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_replica_that_retakes_the_lead_counts_no_lease_that_ended_while_it_followed",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, DOCUMENT).expect("the leader's file");
        let flags = flags(&spec);
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, DOCUMENT).expect("the standby's file");
        let following = self::flags(&own);

        let (mut leader, port) = first_under(slower(), &lease, &flags);
        wait_for_lead(&leader, 0).await;
        let link = Link::connect(dialed(&leader), GATEWAY)
            .await
            .expect("the gateway connects to the first leader");
        let led = link.term_floor();
        let first_welcome = link.welcome();
        let standby_id = "fleet-standby";
        let mut standby = Replica::start_on(
            standby_id,
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &following,
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );
        let (engine, _served) = mock_engine(1).await.expect("a mock engine");
        let channel = Channel::from_shared(format!("http://{}", leader.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        let worker = through_the_door(&mut door, engine)
            .await
            .expect("the door takes a worker");
        first_document(&mut door)
            .await
            .expect("the first leader has applied its routing policy");

        let gone = Link::connect(dialed(&leader), "gone-gateway")
            .await
            .expect("a second gateway connects");
        let held = dispatch(&link, b"in-flight").await;
        dispatch(&gone, b"abandoned").await;
        wait_for_leases(&mut door, 2).await;
        assert_eq!(in_flight(&mut door).await, 2);

        step_down(&mut door, standby_id).await;
        wait_for_lead(&standby, led).await;
        drop(gone);
        link.redial(dialed(&standby), GATEWAY)
            .await
            .expect("the gateway follows its request to the standby");
        let took = link.term_floor();
        assert!(took > led, "a take above term {led}");
        assert_eq!(link.welcome().leases_restored, 1);

        let channel = Channel::from_shared(format!("http://{}", standby.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut promoted = GrandCentralClient::new(channel);
        let [row]: [proto::LeaseRow; 1] = wait_for_leases(&mut promoted, 1)
            .await
            .try_into()
            .expect("only the returning gateway restored a lease");
        assert_eq!(
            (row.gateway_id.as_str(), row.worker_id, row.dispatched),
            (GATEWAY, worker, true),
            "{row:?}"
        );
        assert_eq!(row.lease.map(|lease| lease.id), Some(held.id), "{row:?}");
        assert_eq!(in_flight(&mut promoted).await, 1);

        link.queue_frame(gateway_frame::Frame::Completed({
            let mut built = proto::Completed::default();
            built.lease_id = held.id;
            built.side = held.side;
            built.class = proto::completed::Class::Ok.into();
            built
        }));
        wait_for_leases(&mut promoted, 0).await;
        let closed = link.ended();
        assert!(closed.is_none(), "the session took the report: {closed:?}");
        assert_eq!(in_flight(&mut promoted).await, 0);

        step_down(&mut promoted, &first_welcome.controller_id).await;
        standby.terminate().expect("the second leader stops");
        wait_for_lead(&leader, took).await;

        let before = leases(&mut door)
            .await
            .expect("the returning leader's leases");
        let at_take = (before.len(), in_flight(&mut door).await);
        link.redial(dialed(&leader), GATEWAY)
            .await
            .expect("the gateway returns to the first replica");
        assert!(link.term_floor() > took);
        assert_eq!(link.welcome().leases_restored, 0);
        let after = leases(&mut door)
            .await
            .expect("the leases after the welcome");
        let at_welcome = (after.len(), in_flight(&mut door).await);
        assert_eq!(
            (at_take, at_welcome),
            ((0, 0), (0, 0)),
            "leases at takeover {before:?}, after Welcome {after:?}"
        );

        drop(link);
        leader.terminate().expect("the first leader stops");
        for replica in [&mut leader, &mut standby] {
            let stopped = replica.exited().expect("the replica stops");
            assert!(stopped.success(), "a clean stop: {stopped}");
        }
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

const PAIRED: &str = "apiVersion: smg.policy/v1
profiles:
  side:
    filter: [healthy]
    score: []
    pick: round-robin
bindings:
  - plan: pd-pair
    profile: { prefill: side, decode: side }
";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_pair_in_flight_keeps_both_sides_at_the_standby_that_takes_the_lead() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_pair_in_flight_keeps_both_sides_at_the_standby_that_takes_the_lead",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, PAIRED).expect("the leader's file");
        let flags = flags(&spec);
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, PAIRED).expect("the standby's file");
        let following = self::flags(&own);

        let (mut leader, port) = first_under(slower(), &lease, &flags);
        let asked = Instant::now();
        let link = loop {
            match Link::connect(dialed(&leader), GATEWAY).await {
                Ok(link) => break link,
                Err(refused) => assert!(
                    asked.elapsed() < ROOM,
                    "the first replica leads inside the room: {refused}"
                ),
            }
            tokio::time::sleep(PACE).await;
        };
        let led = link.term_floor();
        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &following,
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );
        let channel = Channel::from_shared(format!("http://{}", leader.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        let (prefills, _prefilling) = mock_engine(1).await.expect("a mock engine");
        let (decodes, _decoding) = mock_engine(1).await.expect("a mock engine");
        let mut workers = Vec::new();
        let roles = [proto::Role::Prefill, proto::Role::Decode];
        for (engine, role) in [prefills, decodes].into_iter().zip(roles) {
            let worker = through_the_door_as(&mut door, engine, role).await;
            workers.push(worker.expect("the door takes a worker"));
        }
        let registered = Instant::now();
        while !applied_since(&standby, registered)
            .await
            .expect("the standby's metrics page")
        {
            assert!(
                registered.elapsed() < ROOM,
                "the standby applies a frame behind the registrations inside the room: {}",
                standby.log()
            );
            tokio::time::sleep(PACE).await;
        }

        let mut ask = DecideRequest::default();
        ask.request_id = b"pair-in-flight".to_vec();
        ask.facts = Some({
            let mut request_facts = RequestFacts::default();
            request_facts.model = MODEL.to_owned();
            request_facts.budget_micros = 5_000_000;
            request_facts.phase = proto::Phase::Prefill.into();
            request_facts
        });
        let (decision, _) = link.ask(ask, ROOM).await.expect("the leader answers");
        let (Some(Outcome::Pick(_)), [prefill, decode]) =
            (&decision.outcome, decision.leases.as_slice())
        else {
            panic!("a pair's pick under a lease a side: {decision:?}");
        };
        assert_eq!(prefill.id, decode.id, "one id: {decision:?}");
        for side in [prefill, decode] {
            link.queue_frame(gateway_frame::Frame::Dispatched({
                let mut dispatched = proto::Dispatched::default();
                dispatched.lease_id = side.id;
                dispatched.target_index = side.target_index;
                dispatched.side = side.side;
                dispatched.since_decision_micros = 0;
                dispatched
            }));
        }

        let mut down = proto::StepDownRequest::default();
        down.successor = String::new();
        down.wait_ms = 30_000;
        let answered = door.step_down(stating(down)).await;
        answered.expect("the leader steps down");
        let asked = Instant::now();
        while let Err(refused) = link.redial(dialed(&standby), GATEWAY).await {
            assert!(
                asked.elapsed() < ROOM,
                "the standby leads inside the room: {refused}"
            );
            tokio::time::sleep(PACE).await;
        }
        assert!(link.term_floor() > led, "a take above term {led}");
        assert_eq!(link.welcome().leases_restored, 2);

        let channel = Channel::from_shared(format!("http://{}", standby.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut promoted = GrandCentralClient::new(channel);
        let mut rows = leases(&mut promoted)
            .await
            .expect("the new leader's leases");
        rows.sort_by_key(|row| row.lease.map(|lease| lease.side));
        let stand = |row: &proto::LeaseRow| {
            let lease = row.lease.map(|lease| (lease.id, lease.side));
            (lease, row.worker_id, row.dispatched)
        };
        let held = [prefill, decode].map(|side| Some((side.id, side.side)));
        assert_eq!(
            rows.iter().map(stand).collect::<Vec<_>>(),
            [(held[0], workers[0], true), (held[1], workers[1], true)],
            "{rows:?}"
        );

        for side in [prefill, decode] {
            link.queue_frame(gateway_frame::Frame::Completed({
                let mut built = proto::Completed::default();
                built.lease_id = side.id;
                built.side = side.side;
                built.class = proto::completed::Class::Ok.into();
                built
            }));
        }
        let ended = Instant::now();
        while !leases(&mut promoted)
            .await
            .expect("the new leader's leases")
            .is_empty()
        {
            assert!(
                ended.elapsed() < ROOM,
                "the reports end the lease inside the room"
            );
            tokio::time::sleep(PACE).await;
        }
        let closed = link.ended();
        assert!(closed.is_none(), "the session took the reports: {closed:?}");

        drop(link);
        for replica in [&mut leader, &mut standby] {
            replica.terminate().expect("the stop's signal");
            let stopped = replica.exited().expect("the replica stops");
            assert!(stopped.success(), "a clean stop: {stopped}");
        }
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

const KEYED: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-smg-routing-key]\n  routing_key:\n    sources:\n      - header: x-smg-routing-key\nprofiles:\n  manual:\n    filter: [healthy, not-overloaded, not-tried]\n    pick: manual\nsessions:\n  sticky:\n    assignment: random\n    ttl_s: 14400\n    sweep_s: 60\n    inflight_cap: 65535\nbindings:\n  - match: { model: \"*\" }\n    profile: manual\n    sessions: sticky\n";

const SESSIONS: u64 = 8;

async fn sent_to(link: &Link, id: String, key: u64) -> Result<u64, String> {
    let mut ask = DecideRequest::default();
    ask.request_id = id.into_bytes();
    ask.facts = Some({
        let mut request_facts = RequestFacts::default();
        MODEL.clone_into(&mut request_facts.model);
        request_facts.budget_micros = 5_000_000;
        request_facts.session_key = Some({
            let mut identity = Identity::default();
            identity.form = Some(Form::Hash(key));
            identity
        });
        request_facts
    });
    let answered = link.ask(ask, ROOM).await;
    let (decision, _) = answered
        .map_err(|none| format!("no decision: {none:?}; the session: {:?}", link.ended()))?;
    let (Some(Outcome::Pick(pick)), [held]) = (&decision.outcome, decision.leases.as_slice())
    else {
        return Err(format!("no single's pick under one lease: {decision:?}"));
    };
    let at = usize::try_from(held.target_index).map_err(|_| "an index past the host's")?;
    let worker = pick
        .targets
        .get(at)
        .ok_or("a lease on no target of its pick")?
        .id;
    link.queue_frame(gateway_frame::Frame::Dispatched({
        let mut dispatched = proto::Dispatched::default();
        dispatched.lease_id = held.id;
        dispatched.target_index = held.target_index;
        dispatched.side = held.side;
        dispatched.since_decision_micros = 0;
        dispatched
    }));
    link.queue_frame(gateway_frame::Frame::Completed({
        let mut built = proto::Completed::default();
        built.lease_id = held.id;
        built.side = held.side;
        built.class = proto::completed::Class::Ok.into();
        built
    }));
    Ok(worker)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_sessions_pin_follows_its_gateway_to_the_standby_that_takes_the_lead() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_sessions_pin_follows_its_gateway_to_the_standby_that_takes_the_lead",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, KEYED).expect("the leader's file");
        let flags = flags(&spec);
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, KEYED).expect("the standby's file");
        let following = self::flags(&own);

        let (mut leader, port) = first_under(slower(), &lease, &flags);
        let asked = Instant::now();
        let link = loop {
            match Link::connect(dialed(&leader), GATEWAY).await {
                Ok(link) => break link,
                Err(refused) => assert!(
                    asked.elapsed() < ROOM,
                    "the first replica leads inside the room: {refused}"
                ),
            }
            tokio::time::sleep(PACE).await;
        };
        let led = link.term_floor();
        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &following,
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );
        let channel = Channel::from_shared(format!("http://{}", leader.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        let mut served = Vec::with_capacity(ENGINES);
        for _ in 0..ENGINES {
            let (engine, stop) = mock_engine(1).await.expect("a mock engine");
            through_the_door(&mut door, engine)
                .await
                .expect("the door takes a worker");
            served.push(stop);
        }
        let registered = Instant::now();
        while !applied_since(&standby, registered)
            .await
            .expect("the standby's metrics page")
        {
            assert!(
                registered.elapsed() < ROOM,
                "the standby applies a frame behind the registrations inside the room: {}",
                standby.log()
            );
            tokio::time::sleep(PACE).await;
        }

        let mut pinned = Vec::new();
        for key in 1..=SESSIONS {
            let sent = sent_to(&link, format!("first-{key}"), key).await;
            pinned.push(sent.expect("the leader places a session's request"));
        }

        let mut down = proto::StepDownRequest::default();
        down.successor = String::new();
        down.wait_ms = 30_000;
        let answered = door.step_down(stating(down)).await;
        answered.expect("the leader steps down");
        let asked = Instant::now();
        while let Err(refused) = link.redial(dialed(&standby), GATEWAY).await {
            assert!(
                asked.elapsed() < ROOM,
                "the standby leads inside the room: {refused}"
            );
            tokio::time::sleep(PACE).await;
        }
        assert!(link.term_floor() > led, "a take above term {led}");
        let restored = u64::from(link.welcome().pins_restored);
        assert_eq!(restored, SESSIONS, "{:?}", link.welcome());

        let mut followed = Vec::new();
        for key in 1..=SESSIONS {
            let sent = sent_to(&link, format!("next-{key}"), key).await;
            followed.push(sent.expect("the new leader places a session's request"));
        }
        assert_eq!(followed, pinned, "each session on its last worker");

        drop(link);
        drop(served);
        for replica in [&mut leader, &mut standby] {
            replica.terminate().expect("the stop's signal");
            let stopped = replica.exited().expect("the replica stops");
            assert!(stopped.success(), "a clean stop: {stopped}");
        }
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

#[test]
fn a_case_skips_only_where_its_address_is_missing_and_never_on_linux_loopback() {
    let standby = IpAddr::from([127, 0, 0, 2]);
    let elsewhere = IpAddr::from([192, 0, 2, 1]);
    let missing = Some(ErrorKind::AddrNotAvailable);
    let in_use = Some(ErrorKind::AddrInUse);
    for (on_linux, ip, refused, skips) in [
        (false, standby, None, false),
        (false, standby, missing, true),
        (false, standby, in_use, false),
        (false, elsewhere, missing, true),
        (true, standby, None, false),
        (true, standby, missing, false),
        (true, standby, in_use, false),
        (true, elsewhere, missing, true),
    ] {
        assert_eq!(
            loopback_alias::skips(on_linux, ip, refused),
            skips,
            "on Linux: {on_linux}, {ip}, refused with {refused:?}"
        );
    }
}

const ADMISSION_DOCUMENT: &str = "apiVersion: smg.policy/v1
generation: 1
profiles:
  default:
    filter: [healthy]
    pick: round-robin
    sent_report_delay_ms: 300000
admissions:
  gate:
    load_limits:
      single:
        - limit: 1
          metrics: [{ name: sent.requests }]
          reopen_at_percent: 100
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 2 }
      size: 4
      queues:
        - size: 4
          timeout_ms: 60000
bindings:
  - match: { model: fleet-model }
    profile: default
    admission: gate
";

async fn queue_ticket(link: &Link, id: &[u8], ticket: Option<u64>) -> u64 {
    let mut ask = DecideRequest::default();
    ask.request_id = id.to_vec();
    ask.holds_requests = true;
    ask.ticket = ticket;
    ask.facts = Some({
        let mut request_facts = RequestFacts::default();
        MODEL.clone_into(&mut request_facts.model);
        request_facts.budget_micros = 5_000_000;
        request_facts
    });
    let (decision, _) = link.ask(ask, ROOM).await.expect("the leader answers");
    assert!(
        matches!(decision.outcome, Some(Outcome::Queue(_))),
        "expected queued ticket, got {decision:?}"
    );
    match decision.outcome {
        Some(Outcome::Queue(queue)) => Some(queue.ticket),
        _ => None,
    }
    .expect("queued outcome checked above")
}

async fn reads_within(
    replica: &Replica,
    name: &str,
    value: f64,
    limit: Duration,
) -> Result<(), f64> {
    let asked = Instant::now();
    loop {
        if let Ok(read) = series(replica, name).await {
            if read == value {
                return Ok(());
            }
            if asked.elapsed() >= limit {
                return Err(read);
            }
        } else if asked.elapsed() >= limit {
            return Err(f64::NAN);
        }
        tokio::time::sleep(PACE).await;
    }
}

fn signal_pid(pid: u32, signal: &str) {
    let status = std::process::Command::new("kill")
        .args([signal, &pid.to_string()])
        .status()
        .expect("send signal");
    assert!(status.success(), "kill {signal} failed: {status}");
}

async fn pause_replica(replica: &Replica, lease: &Path) {
    let lease = lease.to_path_buf();
    let pid = replica.pid();
    tokio::task::spawn_blocking(move || {
        let lock_file = |path: std::path::PathBuf| {
            let file = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .expect("open lease lock");
            file.lock().expect("acquire lease lock");
            file
        };
        let lease_lock = lock_file(lease.with_added_extension("lock"));
        let term_lock = lock_file(
            lease
                .with_added_extension("term")
                .with_added_extension("lock"),
        );
        signal_pid(pid, "-STOP");
        let pid_arg = pid.to_string();
        let deadline = Instant::now() + ROOM;
        let mut stopped = false;
        while Instant::now() < deadline {
            let out = std::process::Command::new("ps")
                .args(["-o", "state=", "-p", &pid_arg])
                .output()
                .expect("read replica process state");
            if String::from_utf8_lossy(&out.stdout).trim().starts_with('T') {
                stopped = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        drop((term_lock, lease_lock));
        assert!(stopped, "replica {pid} did not enter stopped state");
    })
    .await
    .expect("pause replica task");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_demoted_leader_drops_held_tickets_on_step_down_and_lease_loss() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_demoted_leader_drops_held_tickets_on_step_down_and_lease_loss",
    ) {
        return;
    }
    let case = async {
        let dir = tempfile::tempdir().expect("a temp dir");
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = dir.path().join("policy.yaml");
        std::fs::write(&spec, ADMISSION_DOCUMENT).expect("the leader's file");
        let flags = flags(&spec);
        let own = dir.path().join("standby.yaml");
        std::fs::write(&own, ADMISSION_DOCUMENT).expect("the standby's file");
        let following = self::flags(&own);

        let (mut leader, port) = first_of_the_pair(&lease, &flags);
        wait_for_lead(&leader, 0).await;
        let link = Link::connect(dialed(&leader), GATEWAY)
            .await
            .expect("the gateway connects to the first leader");
        let led = link.term_floor();
        let leader_id = link.welcome().controller_id.clone();
        let standby_id = "fleet-standby";
        let mut standby = Replica::start_on(
            standby_id,
            (STANDBY, port),
            Lease::File(&lease),
            ElectionSettings::default(),
            &following,
        )
        .expect("the standby starts");
        assert!(
            standby.logs(|replica| replica.logged(FOLLOWING)).await,
            "the standby follows its leader's log: {}",
            standby.log()
        );

        let (engine, _served) = mock_engine(1).await.expect("a mock engine");
        let channel = Channel::from_shared(format!("http://{}", leader.control))
            .expect("a uri")
            .connect()
            .await
            .expect("the control listener accepts");
        let mut door = GrandCentralClient::new(channel);
        through_the_door(&mut door, engine)
            .await
            .expect("the door takes a worker");
        first_document(&mut door)
            .await
            .expect("the first leader applied its policy");

        let held_metric = "smg_policy_admission_held";
        let fill = dispatch(&link, b"fill").await;
        wait_for_leases(&mut door, 1).await;
        let t1 = queue_ticket(&link, b"wait-1", None).await;
        let t2 = queue_ticket(&link, b"wait-2", None).await;
        assert!(reads(&leader, held_metric, 2.0).await);

        // Part 1: graceful StepDown -> failback -> verify demoted followers drop held tickets.
        step_down(&mut door, standby_id).await;
        wait_for_lead(&standby, led).await;
        assert_eq!(
            reads_within(&leader, held_metric, 0.0, Duration::from_secs(5)).await,
            Ok(()),
            "demoted leader retained held tickets after StepDown"
        );

        link.redial(dialed(&standby), GATEWAY)
            .await
            .expect("gateway connects to standby");
        let term_b = link.term_floor();
        assert_eq!(link.welcome().leases_restored, 1);
        assert_eq!(queue_ticket(&link, b"wait-1-b", Some(t1)).await, t1);
        assert_eq!(queue_ticket(&link, b"wait-2-b", Some(t2)).await, t2);
        assert!(reads(&standby, held_metric, 2.0).await);

        let channel = Channel::from_shared(format!("http://{}", standby.control))
            .expect("a uri")
            .connect()
            .await
            .expect("standby control accepts");
        let mut promoted = GrandCentralClient::new(channel);
        step_down(&mut promoted, &leader_id).await;
        wait_for_lead(&leader, term_b).await;
        assert_eq!(
            reads_within(&standby, held_metric, 0.0, Duration::from_secs(5)).await,
            Ok(()),
            "demoted standby retained held tickets after StepDown"
        );

        link.redial(dialed(&leader), GATEWAY)
            .await
            .expect("gateway fails back to first leader");
        let term_c = link.term_floor();
        assert!(term_c > term_b);
        assert_eq!(link.welcome().leases_restored, 1);
        assert_eq!(queue_ticket(&link, b"wait-1-c", Some(t1)).await, t1);
        assert_eq!(queue_ticket(&link, b"wait-2-c", Some(t2)).await, t2);
        assert!(reads(&leader, held_metric, 2.0).await);

        // Part 2: abrupt lease loss via SIGSTOP -> standby takes over -> SIGCONT.
        pause_replica(&leader, &lease).await;
        wait_for_lead(&standby, term_c).await;
        signal_pid(leader.pid(), "-CONT");
        assert_eq!(
            reads_within(&leader, held_metric, 0.0, Duration::from_secs(5)).await,
            Ok(()),
            "demoted leader retained held tickets after SIGSTOP/SIGCONT"
        );

        link.redial(dialed(&standby), GATEWAY)
            .await
            .expect("gateway connects after SIGSTOP takeover");
        link.queue_frame(gateway_frame::Frame::Completed({
            let mut built = proto::Completed::default();
            built.lease_id = fill.id;
            built.side = fill.side;
            built.class = proto::completed::Class::Ok.into();
            built
        }));
        wait_for_leases(&mut promoted, 0).await;
        assert!(reads(&leader, held_metric, 0.0).await);
        assert!(reads(&standby, held_metric, 0.0).await);

        drop(link);
        for replica in [&mut leader, &mut standby] {
            replica.terminate().expect("stop signal");
            let stopped = replica.exited().expect("clean exit");
            assert!(stopped.success(), "a clean stop: {stopped}");
        }
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}
