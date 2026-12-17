//! The fleet's failover end to end: two controllers as processes of their
//! own over one lease file, mock engines, and the reference client as the
//! gateway. The standby follows its leader's log. The leader is killed
//! between two asks of the gateway's traffic, its lease unreleased; the
//! standby takes the lease when the dead leader's hold of it runs out, and
//! the gateway that turns to it is answered under a higher term, each
//! routing key on the worker the dead leader named, by a controller that
//! reads the engines' pushed loads itself.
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

use engines::mock_engine;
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

/// The one model the fleet serves.
const MODEL: &str = "fleet-model";

/// The name the gateway states.
const GATEWAY: &str = "fleet-gateway";

/// The name the operator states on the control listener.
const OPERATOR: &str = "fleet-operator";

/// The fleet's engines.
const ENGINES: usize = 3;

/// The routing keys the gateway asks, round after round.
const KEYS: u64 = 64;

/// The leader's address and the standby's: replicas of one lease listen on
/// one replication port, each at an address of its own.
const LEADER: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const STANDBY: IpAddr = IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2));
const LEADER_ID: &str = "fleet-leader";

/// How often each replica's load monitor polls an engine: the flag's one
/// second.
const POLL: Duration = Duration::from_secs(1);

/// A wait's step.
const PACE: Duration = Duration::from_millis(25);

/// What a standby logs when its stream to its leader stands.
const FOLLOWING: &str = "following the leader's log";

/// What a leader logs when a renewal of its lease lands past its renew
/// deadline: nobody led from that deadline until the renewal landed.
const FENCED: &str = "a renewal landed on a fence that had closed; nobody leads from the renew deadline until a renewal under the deadline lands";

/// The words a standby that is not synced refuses a watch with, and ends
/// its open watches with.
const CUT_OFF: &str = "this replica does not lead and is not synced with a leader's log";

/// A standby's two series: whether it is synced with its leader, and the
/// age in seconds of the last frame it applied.
const SYNCED: &str = "smg_grand_central_replication_synced";
const LAG: &str = "smg_grand_central_replication_lag_seconds";

/// A synced standby's warning and series while its spec file differs from its leader's spec.
const DIFFERS: &str = "this replica's spec file differs from the spec its leader runs";
const FILE_DIFFERS: &str = "smg_grand_central_spec_file_differs";

/// The document both replicas run: the ring preset's one profile.
const DOCUMENT: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\n";

/// The leader's file after its change: the same profile under a written
/// binding, so the routing is the same and the document is another one.
const CHANGED: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n  - match: { model: \"*\" }\n    profile: default\n";

/// The standby's file after its change, a third document with the same
/// routing: what a promoted standby applies from its own file.
const OWN: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n  - match: { model: fleet-model }\n    profile: default\n  - match: { model: \"*\" }\n    profile: default\n";

/// `message` as a call that states the operator's name: a listener its
/// operator named takes the name a call states.
fn stating<T>(message: T) -> Request<T> {
    let mut call = Request::new(message);
    call.metadata_mut()
        .insert("x-smg-principal", AsciiMetadataValue::from_static(OPERATOR));
    call
}

/// Registers the engine at `engine` through the door as a worker of the
/// model and returns the worker's id. Its checks are off, so it is ready
/// from its registration: no prober of the case writes a store it does not
/// hold. The door opens once the election's steps are told, so a refusal is
/// asked again inside the room.
async fn through_the_door(
    door: &mut GrandCentralClient<Channel>,
    engine: SocketAddr,
) -> Result<u64, String> {
    through_the_door_as(door, engine, proto::Role::Single).await
}

/// [`through_the_door`], for a worker of the role `role`: one side of a
/// pair, or a single.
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

/// [`document`], asked again inside the room while the replica holds none: a
/// new leader's first document lands a moment behind the start of its lead,
/// and its standby is told it behind that.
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

/// The document the replica behind `door` runs, as its operator reads it.
async fn document(
    door: &mut GrandCentralClient<Channel>,
) -> Result<proto::PolicySpecDocument, String> {
    door.get_policy_spec(stating(proto::GetPolicySpecRequest::default()))
        .await
        .map(tonic::Response::into_inner)
        .map_err(|status| format!("the door answered no document: {status}"))
}

/// The gateway's session at `replica`, opened once the replica leads: a
/// dial that is refused, or told another leader, is made again inside the
/// room.
async fn session_at(replica: &Replica) -> Result<Client, String> {
    session_within(replica, ROOM).await
}

/// [`session_at`] behind the kill of the leader of a pair that runs
/// `timings`. A standby takes a dead leader's lease once the record stood
/// unchanged for the lease's duration by the standby's own clock, and no
/// sooner. That time is the lease's own: it is waited ahead of the room.
async fn session_behind_a_kill(
    replica: &Replica,
    timings: ElectionSettings,
) -> Result<Client, String> {
    session_within(replica, timings.duration + ROOM).await
}

/// The gateway's session at `replica`, opened once the replica leads: a
/// dial that is refused, or told another leader, is made again inside
/// `wait`. A refusal past it carries the replica's log, which says when it
/// took the lease, or that it took none.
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

/// Where a gateway's link dials `replica`.
fn dialed(replica: &Replica) -> Endpoint {
    Endpoint::from_shared(format!("http://{}", replica.gateway)).expect("a URI")
}

/// The single leases the leader behind `door` holds, as its operator reads
/// them.
async fn leases(door: &mut GrandCentralClient<Channel>) -> Result<Vec<proto::LeaseRow>, String> {
    let mut asked = proto::SnapshotRequest::default();
    asked.slices = vec![Slice::Leases.into()];
    door.get_snapshot(stating(asked))
        .await
        .map(|told| told.into_inner().leases)
        .map_err(|status| format!("the door answered no snapshot: {status}"))
}

/// Whether `error` is a session its controller ended because it stopped
/// leading, or leads under a later term: a gateway opens its session again.
fn ended(error: &client::Error) -> bool {
    matches!(error, client::Error::Status(status) if status.code() == Code::Aborted)
}

/// One ask of the routing key `key`, the `n`th of the case: the worker its
/// pick names first. Its lease is given up on the session, as a gateway
/// whose client left. The session stands at `replica`.
///
/// A leader whose renewal lands past its renew deadline leads nobody until
/// one lands in time, and the lease's store on a busy host can hold a
/// renewal that long. Meanwhile it answers that it does not lead: a gateway
/// asks again. A renewal that took the deadline whole ends the session,
/// which a gateway hears at its next report: it opens its session again
/// and says the report there. The case does both, inside the room.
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

/// A series' value on `replica`'s metrics page, by its name: the last field
/// of the series' line.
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

/// Whether the series `name` on `replica` reads `value` inside the room.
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

/// Whether `replica` logged `message` as a warning.
fn warned(replica: &Replica, message: &str) -> bool {
    replica
        .log()
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .any(|entry| entry["level"] == "WARN" && entry["fields"]["message"] == message)
}

/// Whether `standby` reads synced with its leader and applied its last
/// frame after `since`.
async fn applied_since(standby: &Replica, since: Instant) -> Result<bool, String> {
    let synced = series(standby, SYNCED).await? > 0.5;
    let age = Duration::try_from_secs_f64(series(standby, LAG).await?)
        .map_err(|error| format!("the lag is no age: {error}"))?;
    Ok(synced && age < since.elapsed())
}

/// A watch's next word inside the room: an event, or the status that ends
/// its stream.
async fn told(watch: &mut Streaming<proto::WorkerEvent>) -> Result<proto::WorkerEvent, Status> {
    tokio::time::timeout(ROOM, watch.message())
        .await
        .expect("an event inside the room")
        .map(|event| event.expect("an event, not the stream's end"))
}

/// The load polls the engine at `engine` has answered.
fn polls(engine: SocketAddr) -> usize {
    mock_worker::overrides::for_port(engine.port()).loads_polls()
}

/// A replica's flags: the spec file, the names its control and replication
/// listeners take as told, and a load poll a second.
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

/// How many of the pairs' own numbers a leader's start tries.
const NUMBERS: usize = 16;

/// The first replica of a pair, with the pair's replication port: under the
/// election's default timings, on a port of the pairs' own numbers, so no
/// bind of port 0 is handed it on either address. The leader's own bind
/// takes the number. A start that a holder of the number refuses goes on to
/// the next, and so does one whose number is held on the standby's address,
/// by a standby that outlived its leader.
fn first_of_the_pair(lease: &Path, flags: &[&OsStr]) -> (Replica, u16) {
    first_under(ElectionSettings::default(), lease, flags)
}

/// The slower timing the controller's own help names for a lease file on
/// a busy volume. It is a lease of 15 s, a renew deadline of 10 s and a
/// renewal every 2 s. A pair runs it where its case asks the first
/// replica a call that a leader alone answers, or follows that replica
/// through a change of its file. Under the default deadline, one renewal
/// whose durable write a busy host holds for two seconds closes that
/// replica's fence: the call finds no leader, and nobody replicates the
/// change.
///
/// The pair's first lead opens one renew deadline after its take. A
/// planned hand-over waits on none of the three numbers: a standby takes
/// a leader's release at its next look.
fn slower() -> ElectionSettings {
    let mut timings = ElectionSettings::default();
    timings.duration = Duration::from_secs(15);
    timings.renew_deadline = Duration::from_secs(10);
    timings.renew_period = Duration::from_secs(2);
    timings
}

/// [`first_of_the_pair`] under `timings`.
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

/// The whole case's bound: its waits sum to seconds on an idle host.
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

        // The first replica leads alone; the second starts at an address of
        // its own on the same port, finds the lease held and follows the
        // leader's log. The pair runs under the slower timing ([`slower`]):
        // the traffic asks the first replica while it leads. Under the
        // default timing one renewal that a busy host holds past the lease
        // hands the lead to the standby, and the traffic finds no leader.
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

        // The fleet registers at the leader, each engine ready from its
        // registration.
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

        // Both files change, each to another document. The leader's watch
        // applies its own as the next generation. The standby's watch shows
        // its door the file and applies nothing while it follows: its
        // document is its leader's.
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
        // The standby's frames are read behind the registrations and the
        // leader's apply: both stand behind a frame younger than this.
        let registered = Instant::now();

        // A registration is in force for a decision at its answer. The keys
        // are placed once a round of them names every engine: each answer
        // behind it is over the whole fleet.
        let mut asked = 0;
        let whole = Instant::now();
        loop {
            let mut named = HashSet::new();
            for key in 1..=KEYS {
                asked += 1;
                if let Ok(worker) = placed(&mut gateway, &leader, key, asked).await {
                    named.insert(worker);
                }
                // An ask can wait a room out by itself: the round ends at
                // its own room, and the assert below reads it.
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

        // The traffic. The gateway asks its keys round after round; the
        // first round places each key, and every later answer names the
        // key's worker. The rounds go on until the standby holds the fleet:
        // synced, with a frame younger than the last registration on two
        // readings a poll apart.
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

        // A gateway that follows the standby holds the fleet there: the
        // rows its leader registered, under the ids the leader gave them,
        // at a place the leader wrote.
        let channel = Channel::from_shared(format!("http://{}", standby.gateway))
            .expect("a uri")
            .connect()
            .await
            .expect("the standby's gateway listener accepts");
        let mut watcher = GrandCentralClient::new(channel);
        // A watch from the start, or from the place of the last event its
        // watcher took.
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

        // The kill, between two asks of the traffic: the leader's process
        // is gone with its lease unreleased, and the ask that follows is
        // answered by nobody.
        leader.kill().expect("the kill");
        leader.exited().expect("a killed leader is gone");
        asked += 1;
        let unanswered = placed(&mut gateway, &leader, 1, asked).await;
        assert!(
            unanswered.is_err(),
            "a dead leader answers no ask: {unanswered:?}"
        );

        // The standby takes the lease when the dead leader's hold of it
        // runs out, and the gateway that turns to it is welcomed there.
        // That hold is the slower timing's lease of 15 s: the wait counts
        // it ahead of the room.
        let mut gateway = session_behind_a_kill(&standby, slower())
            .await
            .expect("the standby leads once the dead leader's hold runs out");
        assert_eq!(gateway.welcome().controller_id, "fleet-standby");
        assert!(
            gateway.term_floor() > led,
            "a promoted standby answers under a term above its leader's"
        );

        // Each routing key is on the worker the dead leader named, by the
        // id the leader gave the row: the ask the kill left unanswered
        // first, asked again under its own id.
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

        // The promoted standby runs the document its leader applied, under
        // the leader's number, until its own watch reads its file as a
        // leader's does: the file changed while it followed, and it is
        // applied as the generation after the leader's. A standby that had
        // not followed the leader's document would count one less, and one
        // that had read its own file while it followed would not be here.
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

        // The promoted standby reads each engine's load itself, from the
        // engine's stream: no other controller is left to, and none polls.
        let reading = Instant::now();
        loop {
            let (_, page) = net::http_get(standby.admin, "/metrics")
                .await
                .expect("the promoted standby's metrics page");
            let read = engines.iter().all(|engine| {
                let worker = format!("worker=\"http://{engine}\"");
                page.lines().any(|line| {
                    line.starts_with("smg_engine_waiting_requests{") && line.contains(&worker)
                })
            });
            if read {
                break;
            }
            assert!(
                reading.elapsed() < ROOM,
                "a promoted standby's own load monitor reads every engine: {page}"
            );
            tokio::time::sleep(PACE).await;
        }
        let polled: Vec<usize> = engines.iter().map(|engine| polls(*engine)).collect();
        assert_eq!(
            polled,
            vec![0; engines.len()],
            "no controller polls a gRPC engine"
        );

        // The watch opened at the standby ended once that standby's sync
        // with its killed leader had lapsed: a standby cut off from its
        // leader ends its watches as it refuses a new one. A watch whose
        // next step found the take's fence leading first stood through. A
        // watcher whose watch ended opens it again from its place, and the
        // promoted standby serves it. By either road the watcher is told
        // the promoted standby's own registration, under the term that
        // replica leads.
        //
        // A promoted standby whose renewal lands past its renew deadline
        // leads nobody until one lands in time, as [`placed`] says of a
        // leader, and it ends its watches there: a watcher opens its
        // watch again. The replica's log names that renewal, and a watch
        // under a term ends nowhere else.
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

/// A rollout of a new file. A replica that starts over the new document
/// beside a leader that runs the old one follows it: it applies none of its
/// own at its start, takes its leader's first generation, reads synced and
/// answers its leader's document. A replica that ran its own document from
/// its start would hold the leader's number over other bytes, and follow
/// nothing. While it follows, it warns of its differing file and its series
/// reads 1. The old leader is killed: the new one runs what its file says,
/// the new document as the next generation, though its file never moved,
/// and its series reads 0, as every leader's does.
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

        // Synced, with a frame applied behind its start, on two readings a
        // poll apart: the leader's first generation landed, and its frames
        // go on landing.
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

        // What it runs is its leader's document, under the leader's number:
        // its own file's is applied nowhere while it follows.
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

        // The old leader ends. The new one reads its file as a start does:
        // its own document is the next generation.
        drop(gateway);
        leader.kill().expect("the kill");
        leader.exited().expect("a killed leader is gone");
        let killed = Instant::now();
        loop {
            // A read is answered through the take: the standby's door holds
            // its document whoever leads.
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

/// A mount one step behind. Both replicas start over one document. The
/// standby's mounted file takes the first of two changes, and its watch
/// shows it to the door. The leader's file takes both, and the standby
/// follows each. The leader is killed. The new leader keeps the document
/// it followed: its file's document stood on it since the file took it,
/// and its leader replaced it, so the take brings nothing older back. The
/// file is left for its next move.
///
/// The pair runs under the slower timing ([`slower`]): the standby follows
/// two changes of its leader's file, and a leader whose fence closed
/// replicates no change.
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

        // The first change reaches the standby's mount, and three looks of
        // its watch show it to the door. Then the leader's file takes both
        // changes, and the standby follows each: its own mount stays one
        // step behind.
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

        // The leader ends, and the standby leads: three looks of its watch
        // later it runs the document it followed, under the same number.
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

/// An operator's `StepDown` at the leader of a pair. The standby follows
/// the leader's log and has acknowledged its head, so the call's wait is
/// met well inside its bound. The leader lets the lease go and answers once
/// it leads no more, and the standby takes the lease under a higher term.
/// The replica that stepped down then refuses the call: it does not lead.
///
/// The pair runs under the slower timing ([`slower`]): the call asks the
/// first replica while it leads.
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

        // One worker registers at the leader: an event the standby applies
        // and acknowledges.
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

        // The wait is far longer than the answer takes: a standby stands
        // at the head.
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

        // The standby takes the lease the leader let go, under a higher
        // term, and the replica that stepped down leads no more.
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

        // The new leader holds the lease as its gateway does: dispatched,
        // on the worker the pick named.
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

        // The request ends: its report ends the lease at the new leader,
        // over the session that stands. A report that states no class is
        // refused: its session ends, and the lease leaves a grace period
        // behind that.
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
        // The first leader must still wait out its hold. Leave it the only candidate.
        standby.terminate().expect("the second leader stops");
        wait_for_lead(&leader, took).await;

        // Read before either gateway can release a lease with its Hello.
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

/// A document whose one binding decides a request at either phase of a
/// pair under the pair plan, each side in its turn.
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

/// A pair in flight crosses a change of leader. The gateway's link took a
/// pair's lease at the leader, a side for its prefill and one for its
/// decode, and reported both dispatches. The leader is told to step down,
/// and the link dials the standby: the pages behind its hello list both
/// sides. The standby that took the lead restores the pair. Its welcome
/// counts two, its operator reads each side dispatched on the worker the
/// pick named, and the reports of the two ends end the lease there.
///
/// The pair runs under the slower timing ([`slower`]), as the single's
/// case does.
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
        // The pair's two workers: one that prefills and one that decodes.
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

        // A request takes its pair's lease at the leader, a side each, and
        // both dispatches are reported.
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

        // The leader lets its lease go. The link dials the standby until
        // it leads: the pages behind its hello list the pair's two sides.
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

        // The new leader holds the pair as its gateway does: each side
        // dispatched, on the worker the pick named for it.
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

        // Each side ends: its report ends that side at the new leader,
        // over the session that stands, and the lease leaves with the last.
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

/// A document whose one binding keeps a session's requests on the worker
/// its first one took, drawn at random: the `manual` preset's rule.
const KEYED: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-smg-routing-key]\nprofiles:\n  manual:\n    filter: [healthy, not-overloaded, not-tried]\n    pick: manual\nsessions:\n  sticky:\n    sticky_header: x-smg-routing-key\n    assignment: random\n    ttl_s: 14400\n    sweep_s: 60\n    inflight_cap: 65535\nbindings:\n  - match: { model: \"*\" }\n    profile: manual\n    sessions: sticky\n";

/// The sessions of the pins' case.
const SESSIONS: u64 = 8;

/// Asks `link` for a single request of the session `key` under `id`,
/// reports its dispatch and its end, and returns the worker it was sent to.
/// An ask with no decision tells why the link's session ended, where it
/// did.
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

/// A session's pin crosses a change of leader. The gateway's link sent a
/// request of each of eight sessions at the leader, which drew each one's
/// worker at random among three. The leader is told to step down, and the
/// link dials the standby: the pages behind its hello list the pins. The
/// standby that took the lead restores them, its welcome counts eight, and
/// each session's next request goes to the worker its last one went to.
///
/// The pair runs under the slower timing ([`slower`]), and the link stands
/// at the first replica before the second one starts, as in the case of
/// the request in flight.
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

        // The first replica leads alone, and the gateway's link stands at
        // it before the second starts.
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

        // One request a session at the leader.
        let mut pinned = Vec::new();
        for key in 1..=SESSIONS {
            let sent = sent_to(&link, format!("first-{key}"), key).await;
            pinned.push(sent.expect("the leader places a session's request"));
        }

        // The leader lets its lease go. The link dials the standby until
        // it leads: the pages behind its hello list each session's pin.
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

        // Each session's next request follows its pin at the new leader.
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
