use std::{
    collections::BTreeSet,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use http::uri::PathAndQuery;
use prost::Message as _;
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
    task::JoinSet,
};
use tonic::{
    client::Grpc,
    codegen::tokio_stream::StreamExt as _,
    transport::{server::TcpIncoming, Channel, Server},
    Code, Request,
};
use tonic_prost::ProstCodec;

use super::{unanswered, Call, Follows, RpcStatus, Service, Shared};
use crate::{
    service::{
        controller,
        controller::{
            config::Scope,
            decision_slots::{tests as bed, DecideCounter, Job, TERM_MARK},
            gateways::tests::PATIENT,
            policy::generations::{tests::LEAST_LOAD, Format, Unanswered},
            principal::{
                gateway_id,
                tests::{stating, told, NO_PRINCIPAL},
                Layer,
            },
            replication::{
                election::{self, ElectionObservation, LeasePlace},
                journaled_at,
                standby::{Lag, LagWriter},
                tests::journaled_from,
            },
            spec_store::{tests::names, SpecStore},
            wire::Checked,
            PROTOCOL_FLOOR, PROTOCOL_VERSION,
        },
        elector::{
            ConditionalWriteOutcome, ElectError, ElectionSettings, Elector, FileLease,
            LeaseBackend, LeaseRecord, MemoryLease, TickOutcome,
        },
        proto::{self, busy::Reason, grand_central_server::GrandCentral},
    },
    stages::registry::StageRegistry,
    store::{MemoryStore, Position},
    tracking::lease::{LeaseId, ReleaseReason},
};

mod admission;
mod explain;
mod policy_spec;
mod regimes;
mod sheds;
mod snapshots;
mod step_down;
mod watches;

const ID: &str = "controller-0";
const ADDRESS: &str = "10.0.0.7:30100";
const IDENTITY: &str = "controller-0@10.0.0.7:30100";

impl Shared {
    /// Only the first `door` captures standby notifications here, without an election thread.
    pub(in crate::service::controller) fn told_through(&self, door: election::ElectionNotifier) {
        let _ = self.election.set(door);
    }
}

fn service(scopes: &[Scope]) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    let (elector, standing, service, _) = service_written(scopes);
    (elector, standing, service)
}

/// The returned writer sets this service's lag. Its fence belongs to the in-memory candidate.
fn service_written(
    scopes: &[Scope],
) -> (
    Elector,
    watch::Sender<ElectionObservation>,
    Service,
    LagWriter,
) {
    let elector = Elector::new(
        Box::new(MemoryLease::new()),
        IDENTITY,
        ElectionSettings::default(),
    )
    .expect("the default settings are in order");
    written_in(elector, scopes, StageRegistry::builtin())
}

/// An uncontested `alone` take opens the fence immediately for one renew deadline.
fn service_alone(scopes: &[Scope]) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    let elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    over(elector, scopes)
}

fn over(
    elector: Elector,
    scopes: &[Scope],
) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    over_in(elector, scopes, StageRegistry::builtin())
}

fn over_in(
    elector: Elector,
    scopes: &[Scope],
    catalog: StageRegistry,
) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    let (elector, standing, service, _) = written_in(elector, scopes, catalog);
    (elector, standing, service)
}

fn written_in(
    elector: Elector,
    scopes: &[Scope],
    catalog: StageRegistry,
) -> (
    Elector,
    watch::Sender<ElectionObservation>,
    Service,
    LagWriter,
) {
    written_as((ID, ADDRESS), elector, scopes, catalog)
}

/// Give each replica its own identity so its answers distinguish it from the others.
fn written_as(
    (id, address): (&str, &str),
    elector: Elector,
    scopes: &[Scope],
    catalog: StageRegistry,
) -> (
    Elector,
    watch::Sender<ElectionObservation>,
    Service,
    LagWriter,
) {
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (side, writer) = bed::written(stood);
    let shared = Arc::new(
        Shared::new(
            id.to_owned(),
            address.to_owned(),
            &elector,
            side,
            bed::followed(journaled_at(&LeasePlace::Process, 0, 2)),
            (Arc::new(catalog), &LeasePlace::Process),
            2,
        )
        .expect("the deciders start"),
    );
    let service = Service::new(scopes.to_vec(), shared);
    (elector, standing, service, writer)
}

/// Carry `last` across calls to catch term regressions between polls.
fn answers_until(
    service: &Service,
    last: &mut u64,
    what: &str,
    met: impl Fn(&proto::LeaderInfo) -> bool,
) -> proto::LeaderInfo {
    let started = Instant::now();
    loop {
        let info = service.leader_info(Instant::now());
        assert!(
            info.term >= *last,
            "{what}: an answer under term {} after one under {last}",
            info.term
        );
        *last = info.term;
        if met(&info) {
            return info;
        }
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "{what} did not happen in 20 s: {info:?}"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

/// A preinstalled callback wins and could count sends against the wrong worker objects or none.
#[cfg(debug_assertions)]
#[tokio::test]
#[should_panic(expected = "before its replica's")]
async fn a_word_given_before_the_replicas_stops_a_debug_build() {
    let elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (_standing, stood) = watch::channel(ElectionObservation::default());
    let journaled = journaled_from(&LeasePlace::Process, 0);
    let (store, log, feed, objects, loads) = bed::followed(journaled);
    store.tell_through(|_, _, _, _, _| {});
    let catalog = Arc::new(StageRegistry::builtin());
    let state = (store, log, feed, objects, loads);
    let _ = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        state,
        (catalog, &LeasePlace::Process),
        1,
    );
}

/// The sweep needs the engine's prefix trees for evictions and worker KV tables for size warnings.
#[tokio::test]
async fn the_services_sweep_keeps_the_trees_and_reads_the_tables_of_its_holder() {
    let elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (_standing, stood) = watch::channel(ElectionObservation::default());
    let journaled = journaled_from(&LeasePlace::Process, 0);
    let (store, log, feed, objects, loads) = bed::followed(journaled);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        (store, log, feed, Arc::clone(&objects), loads),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let told = objects.sent_trees().expect("the holder keeps trees");
    let kept = shared.gateways.kept_trees().expect("the sweep keeps trees");
    assert!(Arc::ptr_eq(kept, &told));
    let written = objects.kv_tables().expect("the holder keeps tables");
    let read = shared
        .gateways
        .read_tables()
        .expect("the sweep reads tables");
    assert!(Arc::ptr_eq(read, &written));
}

/// Calls must update the same holder decisions read. No follower thread propagates changes here.
#[tokio::test]
async fn the_services_calls_write_the_worker_objects_its_decisions_read() {
    use crate::{
        engine::view::WorkerId,
        service::proto::{register_worker_request::Mode, worker_event::Event},
    };

    const TERM: u64 = 3;
    let elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (_standing, stood) = watch::channel(ElectionObservation::default());
    let journaled = journaled_from(&LeasePlace::Process, 0);
    let (store, log, feed, objects, loads) = bed::followed(journaled);
    store.set_term(TERM);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        (Arc::clone(&store), log, feed, Arc::clone(&objects), loads),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let applied = store.apply(bed::preset("round_robin", 1));
    applied.expect("above the unbound start");
    let by = told("operator-a");
    let named = || -> BTreeSet<WorkerId> {
        let frames = (1..=12).map(|seed| bed::frame(seed, u64::from(seed)));
        frames
            .filter_map(|frame| bed::lent_pick(&store, &objects, frame))
            .collect()
    };
    let register = |name: &str| {
        let spec = proto::WorkerSpec {
            url: format!("grpc://{name}:8000"),
            wire: proto::WireMode::Grpc as i32,
            role: proto::Role::Single as i32,
            models: vec![bed::MODEL.to_owned()],
            health_policy: Some(proto::HealthPolicy {
                disabled: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let asked = proto::RegisterWorkerRequest {
            spec: Some(spec),
            mode: Mode::Add as i32,
            wait_ready: false,
            ..Default::default()
        };
        let told = shared.door.register(&by, || Ok(TERM), &asked);
        match told.expect("the service's door takes the worker").event {
            Some(Event::Registered(row)) => WorkerId(row.id),
            other => panic!("no registration in {other:?}"),
        }
    };
    let ids = ["w0", "w1", "w2"].map(register);
    assert_eq!(named(), BTreeSet::from(ids));
    let leave = |id: WorkerId, drain: bool| {
        let row = objects.read_row(id).expect("the row stands");
        let request = proto::DeregisterWorkerRequest {
            worker_id: id.0,
            revision: row.revision,
            drain,
        };
        let told = shared.door.deregister(&by, || Ok(TERM), &request);
        told.expect("the service's door acknowledges");
    };
    leave(ids[0], false);
    assert_eq!(named(), BTreeSet::from([ids[1], ids[2]]));
    leave(ids[1], true);
    assert_eq!(named(), BTreeSet::from([ids[2]]));
}

/// The handover must preserve outstanding leases while the new term starts its own ID sequence.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_leader_at_its_terms_mark_leaves_and_decides_on_under_the_next_term() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::alone(IDENTITY, settings).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_from(&LeasePlace::Process, 0);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        bed::followed((Arc::clone(&store), log, feed)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let mut running = shared.elect(elector, standing).expect("a thread");
    let wait = Duration::from_secs(5);

    let begun = Instant::now();
    while shared.leading(Instant::now()).is_none() {
        assert!(begun.elapsed() < wait, "no first take");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    bed::fleet(&store, &shared.objects);
    let applied = store.apply(bed::preset("random", 1));
    applied.expect("above the unbound start");
    store.spend_ids(u32::MAX - TERM_MARK + 4);

    let (sender, mut answers) = mpsc::channel(64);
    let (mut picks, mut busies, mut sent) = (Vec::<u64>::new(), Vec::new(), 0);
    let begun = Instant::now();
    while picks.iter().filter(|id| **id >> 32 == 2).count() < 32 {
        assert!(
            begun.elapsed() < wait,
            "no pick under the next term: {} picks, {} Busy",
            picks.len(),
            busies.len()
        );
        sent += 16;
        for answer in bed::burst(&shared.deciders, &sender, &mut answers).await {
            match answer {
                Ok(id) => picks.push(id),
                Err(reason) => busies.push(reason),
            }
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    assert_eq!(picks.len() + busies.len(), sent);
    assert!(
        busies.iter().all(|reason| *reason == Reason::NotLeader),
        "{busies:?}"
    );
    let unleased = shared.deciders.counts().count(DecideCounter::LeaseIdsSpent);
    assert_eq!(unleased, 0);
    let old = picks.iter().take_while(|id| **id >> 32 == 1).count();
    let (old, new) = picks.split_at(old);
    assert!(old.contains(&(1 << 32 | u64::from(TERM_MARK))));
    assert_eq!(new.first(), Some(&(2 << 32 | 1)));
    assert!(new.iter().all(|id| id >> 32 == 2), "{new:?}");
    assert_eq!(picks.iter().collect::<BTreeSet<_>>().len(), picks.len());
    let last = LeaseId(*old.last().expect("a pick under the first term"));
    let leases: &MemoryStore = store.as_ref();
    assert!(leases.get(bed::GATEWAY, last).is_some());
    assert!(leases.released(bed::GATEWAY, last, None, ReleaseReason::ClientGone));

    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

/// The deciders' notifier must hold a weak reference so it cannot keep the election alive.
#[tokio::test]
async fn an_election_dropped_without_a_stop_ends_while_the_deciders_hold_its_door() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::alone(IDENTITY, settings).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_from(&LeasePlace::Process, 0);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        bed::followed((store, log, feed)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let running = shared.elect(elector, standing).expect("a thread");
    let patience = Duration::from_secs(20);
    let mut looks = shared.steps();
    {
        let led = looks.wait_for(|standing| standing.holder == IDENTITY);
        let led = tokio::time::timeout(patience, led).await;
        assert!(matches!(led, Ok(Ok(_))), "the first take");
    }

    // The thread's end drops the standing's sender: no look follows it.
    drop(running);
    let ended = async { while looks.changed().await.is_ok() {} };
    tokio::time::timeout(patience, ended)
        .await
        .expect("the election thread ends within 20 s of its handle's drop");
    assert_eq!(shared.leading(Instant::now()), None);
    assert!(looks.borrow().holder.is_empty(), "the lease is given up");
}

/// Apply the deferred spec under the fence after the stamp so only a leading take publishes it.
#[tokio::test]
async fn a_deferred_document_stands_a_moment_behind_the_first_term() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::alone(IDENTITY, settings).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_from(&LeasePlace::Process, 0);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        bed::followed((store, log, feed)),
        // A file lease models a lease another replica can take.
        (
            Arc::new(StageRegistry::builtin()),
            &LeasePlace::File("shared".into()),
        ),
        1,
    )
    .expect("the decider starts");
    shared
        .generations
        .start_with(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    assert_eq!(shared.store.snapshot().spec().generation(), 0);

    let mut running = shared.elect(elector, standing).expect("a thread");
    let stands = async {
        while shared.store.snapshot().spec().generation() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(Duration::from_secs(20), stands)
        .await
        .expect("the first take applies the start's document within 20 s");
    assert_eq!(shared.store.snapshot().spec().generation(), 1);
    assert_eq!(
        shared.leader(Instant::now()).term,
        1,
        "under its first term"
    );

    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

/// Who may take the lease a leader hands over at its term's mark.
#[derive(Clone, Copy, Debug)]
enum Place {
    /// The leader is alone over a lease of its own.
    Alone,
    /// One replica over a shared lease, and no standby.
    Shared,
    /// A shared lease a standby looks at.
    Standby,
}

/// Measure from the burst containing the mark to the last old-term burst, then to the
/// standby's open fence or this replica's first observed new-term pick. Count `Busy`
/// answers from this replica in bursts after the marked one.
async fn left_with_no_leader(
    place: Place,
    settings: ElectionSettings,
) -> (Duration, Duration, usize) {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    let elector = match place {
        Place::Alone => Elector::alone(IDENTITY, settings),
        Place::Shared | Place::Standby => {
            Elector::new(Box::new(FileLease::new(&lease)), IDENTITY, settings)
        }
    }
    .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_from(&LeasePlace::Process, 0);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        bed::unserved(stood),
        bed::followed((Arc::clone(&store), log, feed)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let mut running = shared.elect(elector, standing).expect("a thread");
    let (wait, begun) = (Duration::from_secs(60), Instant::now());
    while shared.leading(Instant::now()).is_none() {
        assert!(begun.elapsed() < wait, "no first take");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let mut standby = None;
    if matches!(place, Place::Standby) {
        let other = "controller-1@10.0.0.8:30100";
        let other = Elector::new(Box::new(FileLease::new(&lease)), other, settings)
            .expect("the settings are in order");
        let fence = other.fence();
        let (standing, mut stood) = watch::channel(ElectionObservation::default());
        let store = journaled_from(&LeasePlace::Process, 0).0;
        let running = election::start(other, store, standing).expect("a thread");
        let follows = stood.wait_for(|standing| standing.holder == IDENTITY);
        let followed = tokio::time::timeout(wait, follows).await;
        assert!(
            matches!(followed, Ok(Ok(_))),
            "the standby reads the leader's record"
        );
        standby = Some((fence, running));
    }
    bed::fleet(&store, &shared.objects);
    let applied = store.apply(bed::preset("random", 1));
    applied.expect("above the unbound start");
    store.spend_ids(u32::MAX - TERM_MARK + 4);

    let (sender, mut answers) = mpsc::channel(64);
    let mark = Ok(1 << 32 | u64::from(TERM_MARK));
    let (mut marked, mut last, mut busy) = (None, begun, 0);
    let led = loop {
        assert!(begun.elapsed() < wait, "no leader after the mark");
        let read = bed::burst(&shared.deciders, &sender, &mut answers).await;
        let now = Instant::now();
        if marked.is_some() {
            busy += read.iter().filter(|answer| answer.is_err()).count();
            let led = match &standby {
                Some((fence, _)) => fence.leader_term(now).is_some(),
                None => read
                    .iter()
                    .any(|answer| matches!(answer, Ok(id) if id >> 32 == 2)),
            };
            if led {
                break now;
            }
        } else if read.contains(&mark) {
            marked = Some(now);
        }
        if read
            .iter()
            .any(|answer| matches!(answer, Ok(id) if id >> 32 == 1))
        {
            last = now;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    };
    let marked = marked.expect("the mark's pick came before the next leader");

    let patience = Duration::from_secs(20);
    running.stop();
    tokio::time::timeout(patience, running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
    if let Some((_, other)) = standby.as_mut() {
        other.stop();
        tokio::time::timeout(patience, other.ended())
            .await
            .expect("the standby's thread ends within 20 s of its stop");
    }
    (last.duration_since(marked), led.duration_since(last), busy)
}

/// Run by name with `--ignored` for the Numbers table. The test sets no target handover time.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "a measurement for the Numbers table, run by name"]
async fn the_time_a_terms_mark_leaves_with_no_leader() {
    use std::io::Write as _;

    let mut out = std::io::stdout();
    for place in [Place::Alone, Place::Shared, Place::Standby] {
        let (decided, none, busy) = left_with_no_leader(place, ElectionSettings::default()).await;
        writeln!(
            out,
            "MARK {place:?}: decided on for {decided:?}, no leader for {none:?}, {busy} Busy"
        )
        .expect("stdout");
    }
}

/// Use a memory lease because repeated late disk syncs could keep the fence closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_store_put_back_to_this_runs_older_record_never_lowers_an_answers_term() {
    let lease = MemoryLease::new();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(400),
    };
    let elector = Elector::new(Box::new(lease.clone()), IDENTITY, settings)
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, 2);
    let shared = Arc::new(
        Shared::new(
            ID.to_owned(),
            ADDRESS.to_owned(),
            &elector,
            bed::unserved(stood),
            bed::followed((Arc::clone(&store), log, feed)),
            (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
            2,
        )
        .expect("the deciders start"),
    );
    let service = Service::new(vec![Scope::Gateway], shared);
    let mut running = election::start(elector, store, standing).expect("a thread");
    let mut last = 0;

    let first = answers_until(&service, &mut last, "the first take", |info| info.is_leader);
    assert_eq!(first, answer(ID, ADDRESS, 1, true));
    // Loss and conditional writes share the renewal lock so a racing renewal cannot undo the loss.
    let mut hand = lease.clone();
    let kept = hand
        .read()
        .expect("the store reads")
        .expect("the first take's record");

    // Loss without release costs a full lease duration even for the previous holder.
    let removed = Instant::now();
    lease.lose();
    answers_until(&service, &mut last, "the take after the removal", |info| {
        info.is_leader && info.term == 2
    });
    assert!(
        removed.elapsed() >= settings.duration,
        "the take came {:?} after the removal, sooner than the lost record's duration",
        removed.elapsed()
    );

    // Retry the read and write together if a renewal intervenes. The restored record must stand
    // for its duration before this replica can lead above term 2.
    let restored = (0..100).any(|_| {
        let stored = hand.read().expect("the store reads");
        hand.write(stored.as_ref(), &kept)
            .expect("the store writes")
            == ConditionalWriteOutcome::Done
    });
    assert!(
        restored,
        "the first record went back in none of a hundred tries"
    );
    let fenced = answers_until(
        &service,
        &mut last,
        "the look at the restored record",
        |info| !info.is_leader,
    );
    assert_eq!(fenced, answer("", "", 2, false));
    // A delayed election thread can still open term 2 once more for a pre-restore renewal.
    let third = answers_until(&service, &mut last, "the take above", |info| {
        info.is_leader && info.term > 2
    });
    assert_eq!(third, answer(ID, ADDRESS, 3, true));

    running.stop();
    tokio::time::timeout(Duration::from_secs(20), running.ended())
        .await
        .expect("the election thread ends within 20 s of its stop");
}

fn saw(holder: &str, term: u64) -> ElectionObservation {
    ElectionObservation {
        holder: holder.to_owned(),
        term,
        looked: true,
        takeovers: [0; 2],
    }
}

fn answer(controller_id: &str, address: &str, term: u64, is_leader: bool) -> proto::LeaderInfo {
    proto::LeaderInfo {
        controller_id: controller_id.to_owned(),
        address: address.to_owned(),
        term,
        is_leader,
        synced: false,
        sync: None,
        groups: Vec::new(),
        protocol_min: PROTOCOL_FLOOR,
        protocol_max: PROTOCOL_VERSION,
    }
}

/// `message` as a call the listener's layer placed `subject` on.
fn from<T>(subject: &str, message: T) -> Request<T> {
    let mut request = Request::new(message);
    request.extensions_mut().insert(told(subject));
    request
}

impl Follows {
    pub(in crate::service::controller) fn of(
        lead: election::Leadership,
        lag: Arc<Lag>,
    ) -> Arc<Self> {
        Arc::new(Self { lead, lag })
    }

    pub(in crate::service::controller) fn named_by(refused: &tonic::Status) -> String {
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::Unavailable, super::NOT_SYNCED)
        );
        holder(refused)
    }
}

/// A single `NotLeader` detail carries the address, empty when no leader is named.
fn holder(refused: &tonic::Status) -> String {
    let details = RpcStatus::decode(refused.details()).expect("a google.rpc.Status");
    assert_eq!(
        (details.code, details.message.as_str()),
        (refused.code() as i32, refused.message())
    );
    let [detail] = details.details.as_slice() else {
        panic!("one detail: {details:?}");
    };
    let named = proto::NotLeader::decode(detail.value.as_slice()).expect("a NotLeader");
    named.leader_address
}

/// This replica never took the lease or applied a leader's frame. A synced standby may
/// serve worker watches and operator snapshots. Writes, Explain and replication batches
/// require the leader, as do regime streams in this build.
fn refused_off_the_leader(call: Call) -> Option<(Code, &'static str)> {
    const NOT_LEADING: (Code, &str) = (Code::FailedPrecondition, "this replica does not lead");
    match call {
        Call::RegisterWorker
        | Call::PatchWorker
        | Call::DeregisterWorker
        | Call::Explain
        | Call::StepDown
        | Call::Replicate => Some(NOT_LEADING),
        Call::WatchWorkers | Call::GetSnapshot => Some((Code::Unavailable, super::NOT_SYNCED)),
        Call::WatchRegime => Some((Code::Unavailable, super::STANDBY_REGIME)),
        _ => None,
    }
}

/// A lease whose every write takes `slow`.
struct WritesSlowly {
    lease: MemoryLease,
    slow: Duration,
}

impl LeaseBackend for WritesSlowly {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        thread::sleep(self.slow);
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

/// The fence can hold the new term before the election publishes the take.
#[test]
fn a_take_newer_than_the_last_look_names_nobody() {
    const OTHER: &str = "controller-1@10.0.0.8:30100";
    let settings = ElectionSettings {
        duration: Duration::from_millis(60),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(40),
    };
    let lease = MemoryLease::new();
    let mut other =
        Elector::new(Box::new(lease.clone()), OTHER, settings).expect("the settings are in order");
    // This replica's writes outlive its renew deadline.
    let mut elector = Elector::new(
        Box::new(WritesSlowly {
            lease: lease.clone(),
            slow: settings.renew_deadline + Duration::from_millis(20),
        }),
        IDENTITY,
        settings,
    )
    .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let (store, log, feed) = journaled_at(&LeasePlace::Process, 0, 2);
    let service = Service::new(
        vec![Scope::Gateway],
        Arc::new(
            Shared::new(
                ID.to_owned(),
                ADDRESS.to_owned(),
                &elector,
                bed::unserved(stood),
                bed::followed((store, log, feed)),
                (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
                2,
            )
            .expect("the deciders start"),
        ),
    );

    assert_eq!(
        other.tick(Instant::now()).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(
        elector.tick(Instant::now()).expect("a look"),
        TickOutcome::Following {
            holder: OTHER.to_owned(),
            term: 1
        }
    );
    standing.send_replace(saw(OTHER, 1));
    assert_eq!(
        service.leader_info(Instant::now()),
        answer("controller-1", "10.0.0.8:30100", 1, false)
    );

    // The slow write misses the renew deadline. The fence starts closed and the previous
    // holder never held term 2.
    thread::sleep(settings.duration + Duration::from_millis(20));
    assert_eq!(
        elector.tick(Instant::now()).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(
        service.leader_info(Instant::now()),
        answer("", "", 2, false)
    );

    standing.send_replace(saw(IDENTITY, 2));
    assert_eq!(
        service.leader_info(Instant::now()),
        answer("", "", 2, false)
    );
}

#[test]
fn a_replica_whose_fence_is_open_names_itself_under_the_fences_term() {
    let (mut elector, standing, service) = service(&[Scope::Gateway]);
    assert_eq!(
        service.leader_info(Instant::now()),
        answer("", "", 0, false)
    );

    // On this empty shared lease, the first renewal opens the fence after one renew deadline.
    // Time it from the later of the supplied instant and the clock reading when the write returns.
    let took = Instant::now() + ElectionSettings::default().renew_period;
    assert_eq!(
        elector.tick(took).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    standing.send_replace(saw(IDENTITY, 1));
    assert_eq!(service.leader_info(took), answer("", "", 1, false));
    let taken = took + ElectionSettings::default().renew_deadline;
    assert_eq!(
        elector.tick(taken).expect("the renewal"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(service.leader_info(taken), answer(ID, ADDRESS, 1, true));

    // The record still names this replica after its fence closes.
    let late = taken + ElectionSettings::default().renew_deadline + Duration::from_millis(1);
    assert_eq!(service.leader_info(late), answer("", "", 1, false));

    // An open fence takes precedence over a stale standing.
    standing.send_replace(ElectionObservation::default());
    assert_eq!(service.leader_info(taken), answer(ID, ADDRESS, 1, true));
}

#[test]
fn a_replica_that_does_not_lead_refuses_a_write_in_the_form_every_client_decodes() {
    let (_elector, standing, service) = service(&[Scope::Control]);
    standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
    let refused = service
        .leading(Instant::now())
        .expect_err("this replica follows");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::FailedPrecondition, "this replica does not lead")
    );
    let details = RpcStatus::decode(refused.details()).expect("a google.rpc.Status");
    assert_eq!(
        (details.code, details.message.as_str()),
        (
            Code::FailedPrecondition as i32,
            "this replica does not lead"
        )
    );
    let [detail] = details.details.as_slice() else {
        panic!("one detail: {details:?}");
    };
    assert_eq!(
        detail.type_url,
        "type.googleapis.com/smg.policy.v1.NotLeader"
    );
    let named = proto::NotLeader::decode(detail.value.as_slice()).expect("a NotLeader");
    assert_eq!(
        named,
        proto::NotLeader {
            leader_address: "10.0.0.8:30100".to_owned(),
            successor_id: String::new(),
        }
    );
}

#[test]
fn a_follower_names_the_holder_its_last_look_saw() {
    let (_elector, standing, service) = service(&[Scope::Control]);
    let now = Instant::now();

    standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
    assert_eq!(
        service.leader_info(now),
        answer("controller-1", "10.0.0.8:30100", 4, false)
    );
    // `Credit` uses `known_term`, which must agree with the term on `Busy`.
    let deciders = &service.shared.deciders;
    assert_eq!(deciders.busy(vec![1], Reason::NotLeader).term, 4);
    assert_eq!(deciders.known_term(), 4);

    standing.send_replace(saw("controller-9", 5));
    assert_eq!(
        service.leader_info(now),
        answer("controller-9", "", 5, false)
    );

    // A free lease or failed look preserves the highest term seen.
    standing.send_replace(saw("", 5));
    assert_eq!(service.leader_info(now), answer("", "", 5, false));
    standing.send_replace(ElectionObservation {
        holder: String::new(),
        term: 5,
        looked: false,
        takeovers: [0; 2],
    });
    assert_eq!(service.leader_info(now), answer("", "", 5, false));
}

/// A standby uses the full election identity, even without an address, to time stream retries.
#[test]
fn the_shared_state_says_the_identity_its_elector_elects_under() {
    let (_elector, _standing, service) = service(&[Scope::Replication]);
    assert_eq!(service.shared.identity(), IDENTITY);
    let alone = Elector::alone("controller-9", PATIENT).expect("the settings are in order");
    let (_elector, _standing, service) = over(alone, &[Scope::Replication]);
    assert_eq!(service.shared.identity(), "controller-9");
}

/// Both endpoints count as leading. Just outside them the record still names this replica.
#[test]
fn a_refused_call_names_its_holder_by_the_fence_at_the_calls_own_instant() {
    const NANOSECOND: Duration = Duration::from_nanos(1);
    let (mut elector, standing, service) = service_alone(&[Scope::Control]);
    let opens = Instant::now();
    assert_eq!(
        elector.tick(opens).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    standing.send_replace(saw(IDENTITY, 1));
    let ends = elector.fence().turns_at(opens).expect("the lead ends");
    for (outside, beside) in [(opens - NANOSECOND, opens), (ends + NANOSECOND, ends)] {
        assert_eq!(service.leader_info(beside), answer(ID, ADDRESS, 1, true));
        let refused = service
            .leading(outside)
            .expect_err("the fence is closed at that instant");
        let details = RpcStatus::decode(refused.details()).expect("a google.rpc.Status");
        let [detail] = details.details.as_slice() else {
            panic!("one detail: {details:?}");
        };
        let named = proto::NotLeader::decode(detail.value.as_slice()).expect("a NotLeader");
        assert_eq!(named.leader_address, "", "at {outside:?}");
    }
}

#[test]
fn a_follower_says_its_lag_and_reads_synced_under_the_bound() {
    let (mut elector, standing, service, writer) = service_written(&[Scope::Replication]);
    standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
    let at = Instant::now();
    let info = service.leader_info(at);
    assert!(!info.is_leader && !info.synced && info.sync.is_none());
    writer.applied(at);
    // Use the stored whole-microsecond instant to hit the exclusive bound exactly.
    let lagged = &service.shared.follows.lag;
    let at = at - lagged.age(at).expect("a frame applied");
    let within = lagged.within();
    let lag = |info: &proto::LeaderInfo| info.sync.map(|sync| sync.replication_lag_ms);
    let under = service.leader_info(at + within - Duration::from_millis(1));
    assert!(under.synced);
    assert_eq!(lag(&under), u32::try_from(within.as_millis() - 1).ok());
    let at_it = service.leader_info(at + within);
    assert!(!at_it.synced);
    assert_eq!(lag(&at_it), u32::try_from(within.as_millis()).ok());

    // A leader follows nobody, so even a recent frame gives it no sync state.
    let took = Instant::now();
    elector.tick(took).expect("the take");
    // The wait runs from the take's own read, a moment after `took`.
    let wait = ElectionSettings::default().renew_deadline + Duration::from_secs(1);
    let now = took + wait;
    elector.tick(now).expect("the renewal");
    writer.applied(now);
    let led = service.leader_info(now);
    assert!(led.is_leader && !led.synced && led.sync.is_none());
}

#[test]
fn a_follower_under_a_bound_its_clock_cannot_add_reads_synced() {
    let mut elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    // Adding this bound to the frame instant would overflow the clock.
    let (stood, stop, role, _) = bed::unserved(stood);
    let (writer, endless) = Lag::new(Duration::from_secs(u64::MAX));
    writer.of_one_take();
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (stood, stop, role, endless),
        bed::followed(journaled_from(&LeasePlace::Process, 0)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let service = Service::new(vec![Scope::Replication], Arc::new(shared));
    let at = Instant::now();
    writer.applied(at);
    // Follower sync depends on lag alone, regardless of whom the standing names.
    let standings = [
        (ElectionObservation::default(), "", 0),
        (saw("", 4), "", 4),
        (saw("controller-1@10.0.0.8:30100", 4), "10.0.0.8:30100", 4),
    ];
    // The frame age in milliseconds saturates at the field maximum.
    let day = Duration::from_secs(86_400);
    for (seen, address, term) in standings {
        standing.send_replace(seen);
        for (behind, said) in [(Duration::ZERO, 0), (day, 86_400_000), (60 * day, u32::MAX)] {
            let info = service.leader_info(at + behind);
            assert!(
                !info.is_leader && info.synced,
                "{address:?} {term} {behind:?}"
            );
            assert_eq!(
                (info.address.as_str(), info.term),
                (address, term),
                "{behind:?}"
            );
            let lag = info.sync.map(|sync| sync.replication_lag_ms);
            assert_eq!(lag, Some(said), "{address:?} {term} {behind:?}");
        }
    }

    let took = Instant::now();
    assert_eq!(
        elector.tick(took).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    let led = service.leader_info(took);
    assert!(led.is_leader && !led.synced && led.sync.is_none());
}

#[tokio::test]
async fn leader_answers_on_every_listener_and_for_every_model() {
    for scopes in [
        &[Scope::Gateway][..],
        &[Scope::Control],
        &[Scope::Replication],
    ] {
        let (_elector, standing, service) = service(scopes);
        standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
        for model in ["", "model-a"] {
            let asked = Request::new(proto::LeaderRequest {
                model: model.to_owned(),
            });
            let info = service.leader(asked).await.expect("served").into_inner();
            assert_eq!(
                info,
                answer("controller-1", "10.0.0.8:30100", 4, false),
                "{scopes:?} {model:?}"
            );
        }
    }
}

/// Control listener with an hour's renew deadline and no spec source. A follower sees
/// `controller-1` as the holder.
fn electing(leads: bool) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    electing_in(leads, StageRegistry::builtin())
}

/// The settings of an election no case outlasts: an hour's deadline.
fn outlasting() -> ElectionSettings {
    let hour = Duration::from_secs(3600);
    ElectionSettings {
        duration: 2 * hour,
        renew_period: Duration::from_secs(1),
        renew_deadline: hour,
    }
}

fn electing_in(
    leads: bool,
    catalog: StageRegistry,
) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    let elector = Elector::alone(IDENTITY, outlasting()).expect("the settings are in order");
    let (mut elector, standing, control) = over_in(elector, &[Scope::Control], catalog);
    if leads {
        elector.lead_at(Instant::now());
        // As at a real take, writes need the store to enter the election's term.
        control.shared.store.set_term(1);
        standing.send_replace(saw(IDENTITY, 1));
    } else {
        standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
    }
    (elector, standing, control)
}

/// `electing` with the file spec `LEAST_LOAD` applied as generation 1.
fn sourced(leads: bool) -> (Elector, watch::Sender<ElectionObservation>, Service) {
    let (elector, standing, control) = electing(leads);
    control
        .shared
        .generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    (elector, standing, control)
}

fn apply(
    mode: impl Into<i32>,
    document: impl Into<Vec<u8>>,
    format: &str,
    expected_digest: &str,
) -> Request<proto::ApplyRequest> {
    from(
        "operator-a",
        proto::ApplyRequest {
            document: document.into(),
            format: format.to_owned(),
            mode: mode.into(),
            expected_digest: expected_digest.to_owned(),
        },
    )
}

/// A document that would run: valid, and not the standing one.
const RANDOM: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";
/// A take at or below a followed term leaves writes without a term until a later take.
#[tokio::test]
async fn a_take_that_started_no_term_serves_no_watch_or_membership_call() {
    for followed in [1, 5] {
        let scopes = [Scope::Gateway, Scope::Control];
        let (mut elector, _standing, service) = service_alone(&scopes);
        let place = Position {
            seq: 40,
            term: followed,
        };
        service
            .shared
            .log
            .restart(place)
            .expect("a place the log takes");
        elector.lead_at(Instant::now());
        service.shared.store.set_term(1);
        assert_eq!(service.shared.log.followed(), Some(followed));

        let refused = |answer: Option<tonic::Status>, call: &str| {
            let Some(status) = answer else {
                panic!("{call} was served where the log followed term {followed}");
            };
            assert_eq!(
                (status.code(), status.message()),
                (Code::Unavailable, super::NO_TERM_LED),
                "{call}, the log followed term {followed}"
            );
        };
        let watch = from("gateway-a", proto::WatchWorkersRequest::default());
        refused(service.watch_workers(watch).await.err(), "a watch's open");
        let register = from("operator-a", proto::RegisterWorkerRequest::default());
        refused(
            service.register_worker(register).await.err(),
            "a registration",
        );
        let patch = from("operator-a", proto::PatchWorkerRequest::default());
        refused(service.patch_worker(patch).await.err(), "a patch");
        let removal = from("operator-a", proto::DeregisterWorkerRequest::default());
        refused(service.deregister_worker(removal).await.err(), "a removal");
        // A snapshot header would name a term the store does not lead.
        let snapshot = from("operator-a", proto::SnapshotRequest::default());
        refused(service.get_snapshot(snapshot).await.err(), "a snapshot");
        assert_eq!(service.shared.log.head(), place);
    }
}

#[tokio::test]
async fn a_take_that_started_no_term_serves_no_spec_call() {
    let (mut elector, standing, control) = sourced(false);
    let place = Position { seq: 40, term: 1 };
    control
        .shared
        .log
        .restart(place)
        .expect("a place the log takes");
    elector.lead_at(Instant::now());
    control.shared.store.set_term(1);
    standing.send_replace(saw(IDENTITY, 1));
    let stands = control.shared.generations.standing();
    let answers = [
        control
            .apply_policy_spec(apply(proto::ApplyMode::Enforce, RANDOM, "yaml", ""))
            .await,
        control
            .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "yaml", ""))
            .await,
        control
            .rollback_policy_spec(from("operator-a", proto::RollbackRequest { generation: 1 }))
            .await,
    ];
    for answer in answers {
        let refused = answer.expect_err("refused");
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::Unavailable, super::NO_TERM_LED)
        );
    }
    assert_eq!(control.shared.generations.standing(), stands);
}

/// Use a socket because the replication handler takes a stream of frames.
#[tokio::test]
async fn a_take_that_started_no_term_serves_no_standbys_stream() {
    let (mut elector, _standing, service) = service_alone(&[Scope::Replication]);
    let place = Position { seq: 40, term: 1 };
    service
        .shared
        .log
        .restart(place)
        .expect("a place the log takes");
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    // Aborted at its drop, at the end of the case.
    let mut serving = JoinSet::new();
    serving.spawn(
        Server::builder()
            .add_routes(service.routes(Layer::AsTold))
            .serve_with_incoming(TcpIncoming::from(listener)),
    );
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    let mut client = Grpc::new(channel);
    client.ready().await.expect("the channel is ready");
    let path = PathAndQuery::from_static("/smg.policy.v1.GrandCentral/Replicate");
    // An empty message opens the stream: the lead is read before a frame.
    let refused = client
        .unary(stating("standby-a"), path, ProstCodec::<(), ()>::default())
        .await
        .expect_err("no stream is served");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::NO_TERM_LED)
    );
}

/// The fence still reads the earlier term while the log leads the later one.
#[tokio::test]
async fn a_call_under_a_take_its_store_has_passed_is_told_to_retry() {
    let (mut elector, _standing, service) = service_alone(&[Scope::Gateway]);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    service.shared.store.set_term(2);
    let watch = from("gateway-a", proto::WatchWorkersRequest::default());
    let Err(refused) = service.watch_workers(watch).await else {
        panic!("a watch was opened under a take that is over");
    };
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::TAKE_OVER)
    );
}

/// Only the supplied stop fires. A timer that ends the task later would advance the paused clock.
#[tokio::test(start_paused = true)]
async fn the_presence_tables_task_ends_at_the_stop_it_is_handed() {
    let (_elector, _standing, service) = service_alone(&[Scope::Gateway]);
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(service.shared.presence_task(stopped));
    let early = tokio::time::timeout(Duration::from_secs(3_600), task.join_next()).await;
    assert!(
        early.is_err(),
        "the task ended with no stop said: {early:?}"
    );
    let said = tokio::time::Instant::now();
    stop.send(true).expect("the task holds the receiver");
    tokio::time::timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
    assert_eq!(
        said.elapsed(),
        Duration::ZERO,
        "the task ended in the instant its stop was said"
    );
}

/// `electing` with a spec store in the returned empty directory.
fn stored(
    leads: bool,
) -> (
    tempfile::TempDir,
    Elector,
    watch::Sender<ElectionObservation>,
    Service,
) {
    let dir = tempfile::tempdir().expect("a temp dir");
    let (elector, standing, control) = electing(leads);
    let opened = SpecStore::open(dir.path().to_owned()).expect("the directory opens");
    control
        .shared
        .generations
        .bind_store(opened)
        .expect("the store binds");
    (dir, elector, standing, control)
}

/// Only an absent `TakeLeft` allows fallback to the dial, as with older leaders.
#[test]
fn a_successors_name_binds_to_a_whole_take_left_or_to_the_dial_where_none_is_sent() {
    use super::{nomination, Any, NOT_LEADER, TAKE_LEFT};
    use crate::service::elector::Take;
    let ended = |successor: &str, left: Option<Vec<u8>>| {
        let named = proto::NotLeader {
            leader_address: String::new(),
            successor_id: successor.to_owned(),
        };
        let mut details = vec![Any {
            type_url: NOT_LEADER.to_owned(),
            value: named.encode_to_vec(),
        }];
        details.extend(left.map(|value| Any {
            type_url: TAKE_LEFT.to_owned(),
            value,
        }));
        let words = "this replica no longer leads term 3";
        let details = RpcStatus {
            code: Code::Aborted as i32,
            message: words.to_owned(),
            details,
        };
        tonic::Status::with_details(Code::Aborted, words, details.encode_to_vec().into())
    };
    let whole = proto::TakeLeft {
        holder: "leader-1@a:1".to_owned(),
        acquired_at_micros: 7,
        term: 3,
    };
    let left = |left: proto::TakeLeft| Some(left.encode_to_vec());
    let take = Take {
        holder: whole.holder.clone(),
        stamp: 7,
    };
    let named = |left| Some(("s".to_owned(), left));
    let table = [
        ("no TakeLeft", ended("s", None), named(None)),
        (
            "a whole TakeLeft",
            ended("s", left(whole.clone())),
            named(Some((take, 3))),
        ),
        (
            "no holder",
            ended(
                "s",
                left(proto::TakeLeft {
                    holder: String::new(),
                    ..whole.clone()
                }),
            ),
            None,
        ),
        (
            "no stamp",
            ended(
                "s",
                left(proto::TakeLeft {
                    acquired_at_micros: 0,
                    ..whole.clone()
                }),
            ),
            None,
        ),
        (
            "no term",
            ended(
                "s",
                left(proto::TakeLeft {
                    term: 0,
                    ..whole.clone()
                }),
            ),
            None,
        ),
        (
            "bytes that do not decode",
            ended("s", Some(vec![0xff])),
            None,
        ),
        ("no name", ended("", left(whole)), None),
    ];
    let wrong: Vec<_> = table
        .into_iter()
        .filter(|(_, status, expected)| nomination(status) != *expected)
        .map(|(case, ..)| case)
        .collect();
    assert!(wrong.is_empty(), "cases that differ: {wrong:?}");
}
