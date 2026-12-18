//! Redacted operator snapshots cannot seed replication. An empty slice list requests all slices
//! with keys and skips sessions without keys. Explicit session requests require keys.

use tokio::sync::OwnedMutexGuard;
use tonic::{Response, Status};

use super::*;
use crate::service::{
    controller::workers::worker_wire, proto::replication_event::Event as Sent, replication::Event,
};

type Answered = Result<Response<proto::Snapshot>, Status>;

fn snapshot(slices: &[proto::snapshot_request::Slice]) -> Request<proto::SnapshotRequest> {
    from(
        "operator-a",
        proto::SnapshotRequest {
            slices: slices.iter().map(|slice| i32::from(*slice)).collect(),
            ..Default::default()
        },
    )
}

const STANDBY: &str = "controller-2";

/// The leader starts in term 1. The standby saw term 4 on the lease but has never led
/// or applied a frame. Its snapshot term must come from the log it follows.
struct Pair {
    leading: Elector,
    leader: Service,
    candidate: Elector,
    standby: Arc<Service>,
    lag: LagWriter,
    _sights: [watch::Sender<ElectionObservation>; 2],
}

impl Pair {
    /// With a source, each replica applies the same file independently at startup.
    fn new(sourced: bool) -> Self {
        let (leading, led, leader) = electing(true);
        let candidate = Elector::alone("controller-2@10.0.0.9:30100", outlasting())
            .expect("the settings are in order");
        let (standing, stood) = watch::channel(ElectionObservation::default());
        let (stood, stop, role, _) = bed::unserved(stood);
        // A sync no case outlasts: the clock cannot add this bound to a frame.
        let (lag, read) = Lag::new(Duration::MAX);
        lag.of_one_take();
        let standby = Shared::new(
            STANDBY.to_owned(),
            "10.0.0.9:30100".to_owned(),
            &candidate,
            (stood, stop, role, read),
            bed::followed(journaled_at(&LeasePlace::Process, 0, 2)),
            (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
            2,
        );
        let standby = standby.expect("the deciders start");
        let standby = Service::new(vec![Scope::Control], Arc::new(standby));
        standing.send_replace(saw("controller-1@10.0.0.8:30100", 4));
        if sourced {
            for control in [&leader, &standby] {
                let door = &control.shared.generations;
                door.apply(LEAST_LOAD.into(), Format::Yaml)
                    .expect("a valid document");
            }
        }
        Self {
            leading,
            leader,
            candidate,
            standby: Arc::new(standby),
            lag,
            _sights: [led, standing],
        }
    }

    /// Match the replication stream by attaching the document held for each generation at send
    /// time. Mark the standby synced only after applying the remaining entries.
    fn follow(&self) {
        let door = Arc::clone(&self.standby.shared.generations);
        let follower = self.standby.shared.follower().through(door);
        let log = &self.leader.shared.log;
        let mut place = match follower.place() {
            nothing if nothing == Position::default() => {
                log.first().expect("every write is retained")
            }
            place => place,
        };
        let mut entries = Vec::new();
        loop {
            log.read(place, 64, &mut entries)
                .expect("the place is held");
            let Some(last) = entries.last() else {
                break;
            };
            place = last.at;
            for entry in &entries {
                let mut event = worker_wire::replication(entry);
                if let Event::Generation { generation } = &entry.event {
                    let sent = self.leader.shared.generations.sent(*generation);
                    event.event = Some(Sent::Generation(sent));
                }
                let batch = proto::ReplicationBatch {
                    first_seq: entry.at.seq,
                    term: entry.at.term,
                    events: vec![event],
                    head_seq: entry.at.seq,
                    ..Default::default()
                };
                let applied = follower.apply(&batch, Instant::now());
                assert_eq!(applied, Ok(()), "{entry:?}");
            }
        }
        self.lag.applied(Instant::now());
    }
}

/// The worker ID and revision identify a row for patches. Retained generations allow rollback.
#[tokio::test]
async fn the_leader_serves_the_snapshot_of_its_rows_and_its_spec() {
    use proto::snapshot_request::Slice;

    let (_dir, _elector, _standing, control) = stored(true);
    for document in [LEAST_LOAD, RANDOM] {
        let ran = control
            .apply_policy_spec(apply(proto::ApplyMode::Enforce, document, "yaml", ""))
            .await
            .expect("a verdict")
            .into_inner();
        assert!(ran.accepted, "{ran:?}");
    }
    let url = "grpc://operator-name:s3cret-word@10.0.0.5:8000";
    let spec = proto::WorkerSpec {
        url: url.to_owned(),
        wire: proto::WireMode::Grpc as i32,
        role: proto::Role::Single as i32,
        models: vec!["model-a".to_owned()],
        ..Default::default()
    };
    let request = proto::RegisterWorkerRequest {
        spec: Some(spec),
        ..Default::default()
    };
    let registered = control
        .register_worker(from("operator-a", request))
        .await
        .expect("registered")
        .into_inner();
    let Some(proto::worker_event::Event::Registered(stated)) = registered.event else {
        panic!("a registration's event: {registered:?}");
    };
    // The registration's answer tells its caller the URL it stated.
    assert_eq!(stated.url, url);

    let answer = control
        .get_snapshot(snapshot(&[Slice::Workers, Slice::Spec]))
        .await
        .expect("a snapshot")
        .into_inner();
    assert_eq!(
        (
            answer.term,
            answer.generation,
            answer.controller_id.as_str()
        ),
        (1, 2, ID)
    );
    let [row] = answer.workers.as_slice() else {
        panic!("one row: {answer:?}");
    };
    // Other operators may read this row, so its URL, key and engine must omit userinfo.
    assert_eq!((row.id, row.revision), (stated.id, stated.revision));
    let clean = "grpc://10.0.0.5:8000";
    assert_eq!(
        (
            row.url.as_str(),
            row.registration_key.as_str(),
            row.engine.as_str()
        ),
        (clean, clean, clean)
    );
    assert!(!answer.truncated);
    let status = answer.spec.expect("the spec slice");
    let standing = control.shared.generations.standing();
    assert_eq!(status.generation, 2);
    assert_eq!(status.digest, standing.1.expect("a digest").to_string());
    assert_eq!(status.retained, [1]);
    assert_eq!(status.source, "api");
    assert_eq!(status.mode, proto::ApplyMode::Enforce as i32);
    assert!(status.applied_unix_micros > 0, "{status:?}");
    assert_eq!(
        (
            answer.replication_seq,
            answer.replication_term,
            answer.membership_epoch
        ),
        (0, 0, 0)
    );
    assert!(answer.ids.is_none() && answer.documents.is_empty());

    let rows = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("the rows")
        .into_inner();
    assert_eq!(
        (rows.workers.len(), rows.spec, rows.generation),
        (1, None, 2)
    );
    let status = control
        .get_snapshot(snapshot(&[Slice::Spec]))
        .await
        .expect("the status")
        .into_inner();
    assert!(status.workers.is_empty() && status.spec.is_some());
}

#[tokio::test]
async fn a_snapshot_keeps_data_parallel_engine_hosts_ports_and_ranks() {
    use prost::Message as _;
    use proto::snapshot_request::Slice;

    let (_dir, _elector, _standing, control) = stored(true);
    for url in [
        "grpc://engine-0:50051",
        "grpc://operator-name:s3cret-word@engine-1:50051",
    ] {
        let request = proto::RegisterWorkerRequest {
            spec: Some(proto::WorkerSpec {
                url: url.to_owned(),
                wire: proto::WireMode::Grpc as i32,
                role: proto::Role::Single as i32,
                models: vec!["model-a".to_owned()],
                dp_size: 4,
                ..Default::default()
            }),
            ..Default::default()
        };
        control
            .register_worker(from("operator-a", request))
            .await
            .expect("registered");
    }

    let answer = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("a snapshot")
        .into_inner();
    let shown: Vec<(&str, &str, &str, u32, u32)> = answer
        .workers
        .iter()
        .map(|row| {
            (
                row.url.as_str(),
                row.registration_key.as_str(),
                row.engine.as_str(),
                row.dp_rank,
                row.dp_size,
            )
        })
        .collect();
    assert_eq!(
        shown,
        vec![
            (
                "grpc://engine-0:50051@0",
                "grpc://engine-0:50051@0",
                "grpc://engine-0:50051",
                0,
                4,
            ),
            (
                "grpc://engine-0:50051@1",
                "grpc://engine-0:50051@1",
                "grpc://engine-0:50051",
                1,
                4,
            ),
            (
                "grpc://engine-0:50051@2",
                "grpc://engine-0:50051@2",
                "grpc://engine-0:50051",
                2,
                4,
            ),
            (
                "grpc://engine-0:50051@3",
                "grpc://engine-0:50051@3",
                "grpc://engine-0:50051",
                3,
                4,
            ),
            (
                "grpc://engine-1:50051@0",
                "grpc://engine-1:50051@0",
                "grpc://engine-1:50051",
                0,
                4,
            ),
            (
                "grpc://engine-1:50051@1",
                "grpc://engine-1:50051@1",
                "grpc://engine-1:50051",
                1,
                4,
            ),
            (
                "grpc://engine-1:50051@2",
                "grpc://engine-1:50051@2",
                "grpc://engine-1:50051",
                2,
                4,
            ),
            (
                "grpc://engine-1:50051@3",
                "grpc://engine-1:50051@3",
                "grpc://engine-1:50051",
                3,
                4,
            ),
        ]
    );
    let bytes = answer.encode_to_vec();
    for secret in ["s3cret-word", "operator-name"] {
        assert!(
            !bytes
                .windows(secret.len())
                .any(|window| window == secret.as_bytes()),
            "the snapshot tells {secret}"
        );
    }
}

/// An unsynced nonleader returns the watch refusal before inspecting snapshot fields.
#[tokio::test]
async fn a_replica_that_is_not_synced_serves_no_snapshot() {
    use proto::snapshot_request::Slice;

    let refuses = async |control: &Service| {
        for request in [
            snapshot(&[Slice::Workers, Slice::Spec]),
            snapshot(&[Slice::Gateways]),
            snapshot(&[Slice::KvIndex]),
            from("operator-a", proto::SnapshotRequest::default()),
        ] {
            let refused = control.get_snapshot(request).await.expect_err("refused");
            assert_eq!(Follows::named_by(&refused), "10.0.0.8:30100");
        }
    };
    let (_elector, _standing, control) = sourced(false);
    refuses(&control).await;

    let pair = Pair::new(true);
    pair.follow();
    let rows = pair.standby.get_snapshot(snapshot(&[Slice::Workers]));
    rows.await.expect("a synced standby answers");
    // Forgetting sync models a change of leader term. A frame from that leader is needed again.
    pair.lag.forget();
    refuses(&pair.standby).await;
}

/// A synced standby gets rows and spec status from the log but uses local plugins and KV tables.
#[tokio::test]
async fn a_synced_standby_serves_its_leaders_rows_and_status_and_its_own_summary() {
    use proto::snapshot_request::Slice;
    use smg_worker::kv_events::port::BatchOutcome;

    use crate::{
        store::{Registrant, Signals, WorkerFacts},
        worker_host::tests::stored_chain,
    };

    let pair = Pair::new(true);
    let leader = &pair.leader.shared;
    // A second document, which the standby did not read itself.
    let changed = leader.generations.apply(RANDOM.into(), Format::Yaml);
    changed.expect("a changed document");
    let registered = |key: &str| {
        let signals = Signals {
            events: true,
            ..Signals::default()
        };
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            models: vec!["model-a".to_owned()],
            dp_size: 1,
            signals,
            ..WorkerFacts::default()
        };
        let written = leader
            .objects
            .upsert(&leader.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let heard = registered("grpc://10.0.0.5:8000");
    let _quiet = registered("grpc://10.0.0.6:8000");
    pair.follow();
    // The standby's own streams wrote two blocks; its leader's wrote none.
    let tables = pair.standby.shared.objects.kv_tables();
    let tables = tables.expect("the replica's tables");
    assert_eq!(
        stored_chain(&tables, heard, 1, &[1, 2]),
        BatchOutcome::Applied
    );

    let slices = [Slice::Workers, Slice::Spec, Slice::Plugins, Slice::KvIndex];
    let led = pair.leader.get_snapshot(snapshot(&slices));
    let led = led.await.expect("the leader's").into_inner();
    let followed = pair.standby.get_snapshot(snapshot(&slices));
    let followed = followed.await.expect("a synced standby's").into_inner();
    let header =
        |answer: &proto::Snapshot| (answer.term, answer.generation, answer.controller_id.clone());
    assert_eq!(header(&led), (1, 2, ID.to_owned()));
    assert_eq!(header(&followed), (1, 2, STANDBY.to_owned()));
    // Each replica measures row age on its own clock.
    let rows = |answer: &proto::Snapshot| {
        let mut rows = answer.workers.clone();
        for row in &mut rows {
            row.admitted_age_ms = 0;
        }
        rows
    };
    assert_eq!(led.workers.len(), 2, "{led:?}");
    assert_eq!(rows(&followed), rows(&led));
    assert_eq!(
        followed.spec.as_ref().map(|status| status.generation),
        Some(2)
    );
    assert_eq!(followed.spec, led.spec);
    let blocks = |answer: &proto::Snapshot| {
        let summed = answer.kv_index.as_ref().expect("the summary");
        (summed.blocks, summed.ranks_live)
    };
    assert_eq!((blocks(&led), blocks(&followed)), ((0, 0), (2, 1)));
    assert_eq!(
        (
            followed.replication_seq,
            followed.replication_term,
            followed.membership_epoch
        ),
        (0, 0, 0)
    );
    assert!(followed.ids.is_none() && followed.documents.is_empty() && !followed.truncated);
    assert!(followed.health.is_empty() && followed.loads.is_empty());
    assert!(followed.leases.is_empty() && followed.gateways.is_empty());
    assert!(followed.plugins.is_empty() && led.plugins.is_empty());
}

/// Local data could hide the leader's health observations, load reports, leases and sessions.
#[tokio::test]
async fn a_synced_standby_refuses_its_leaders_own_state_by_the_slices_names() {
    use proto::snapshot_request::Slice;

    let pair = Pair::new(true);
    pair.follow();
    let all = "SLICE_HEALTH, SLICE_LOADS, SLICE_LEASES, SLICE_GATEWAYS";
    let cases: [(&[Slice], &str); 8] = [
        (&[], all),
        (&[Slice::Health], "SLICE_HEALTH"),
        (&[Slice::Loads], "SLICE_LOADS"),
        (&[Slice::Leases], "SLICE_LEASES"),
        (&[Slice::Gateways], "SLICE_GATEWAYS"),
        // A single leader-only slice rules out a partial answer.
        (&[Slice::Workers, Slice::Health], "SLICE_HEALTH"),
        (
            &[Slice::Gateways, Slice::Spec, Slice::KvIndex],
            "SLICE_GATEWAYS",
        ),
        // Every one, in the contract's order whatever the request's.
        (
            &[
                Slice::Gateways,
                Slice::Leases,
                Slice::Loads,
                Slice::Health,
                Slice::Workers,
            ],
            all,
        ),
    ];
    for (slices, own) in cases {
        let refused = pair.standby.get_snapshot(snapshot(slices));
        let refused = refused.await.expect_err("refused");
        let words = format!(
            "slices: a standby does not serve its leader's own state ({own}): it serves SLICE_WORKERS, SLICE_SPEC, SLICE_PLUGINS, SLICE_KV_INDEX"
        );
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::Unavailable, words.as_str()),
            "{slices:?}"
        );
        assert_eq!(holder(&refused), "10.0.0.8:30100");
    }
    let own = [Slice::Health, Slice::Loads, Slice::Leases, Slice::Gateways];
    let served = pair.leader.get_snapshot(snapshot(&own));
    served.await.expect("the leader serves its own state");
    let every = pair.leader.get_snapshot(snapshot(&[]));
    let every = every.await.expect("the leader serves every slice");
    let every = every.into_inner();
    assert!(every.spec.is_some() && every.kv_index.is_some());
    assert!(every.sessions.is_empty() && every.plugins.is_empty());
    assert_eq!((every.controller_id.as_str(), every.truncated), (ID, false));
}

/// The log carries no session pins, so a standby cannot report the leader's pins.
#[tokio::test]
async fn a_synced_standby_refuses_the_sessions_slice_by_its_name() {
    use proto::snapshot_request::Slice;

    let pair = Pair::new(true);
    pair.follow();
    let asking = |slices: &[Slice]| {
        let keyed = proto::SnapshotRequest {
            session_keys: vec![7],
            ..snapshot(slices).into_inner()
        };
        from("operator-a", keyed)
    };
    let cases: [(&[Slice], &str); 4] = [
        (
            &[],
            "SLICE_HEALTH, SLICE_LOADS, SLICE_SESSIONS, SLICE_LEASES, SLICE_GATEWAYS",
        ),
        (&[Slice::Sessions], "SLICE_SESSIONS"),
        (&[Slice::Workers, Slice::Sessions], "SLICE_SESSIONS"),
        (
            &[Slice::Sessions, Slice::Health],
            "SLICE_HEALTH, SLICE_SESSIONS",
        ),
    ];
    for (slices, own) in cases {
        let refused = pair.standby.get_snapshot(asking(slices));
        let refused = refused.await.expect_err("refused");
        let words = format!(
            "slices: a standby does not serve its leader's own state ({own}): it serves SLICE_WORKERS, SLICE_SPEC, SLICE_PLUGINS, SLICE_KV_INDEX"
        );
        assert_eq!(
            (refused.code(), refused.message()),
            (Code::Unavailable, words.as_str()),
            "{slices:?}"
        );
        assert_eq!(holder(&refused), "10.0.0.8:30100");
    }
    let unkeyed = pair.standby.get_snapshot(snapshot(&[Slice::Sessions]));
    let unkeyed = unkeyed.await.expect_err("refused");
    assert_eq!(unkeyed.code(), Code::InvalidArgument, "{unkeyed:?}");
    let served = pair.leader.get_snapshot(asking(&[Slice::Sessions]));
    served.await.expect("the leader tells the sessions asked");
}

/// Request errors take precedence even when a synced standby cannot serve another slice.
#[tokio::test]
async fn a_synced_standby_refuses_a_snapshot_by_its_requests_field_first() {
    use proto::snapshot_request::Slice;

    const NO_SOURCE: &str =
        "slices: SLICE_SPEC is not served by a controller started with no spec source";

    let pair = Pair::new(false);
    pair.follow();
    let refused = async |request: Request<proto::SnapshotRequest>| {
        let refused = pair.standby.get_snapshot(request).await;
        let refused = refused.expect_err("refused");
        assert_eq!(refused.code(), Code::Unimplemented, "{refused:?}");
        refused.message().to_owned()
    };
    let every = refused(from("operator-a", proto::SnapshotRequest::default())).await;
    assert_eq!(every, NO_SOURCE);
    let own = pair.standby.get_snapshot(snapshot(&[Slice::Plugins]));
    let own = own.await.expect("its own plugins").into_inner();
    assert!(own.plugins.is_empty() && !own.truncated);
    assert_eq!(own.controller_id, STANDBY);
    let plain = proto::SnapshotRequest {
        plain_identifiers: true,
        ..snapshot(&[Slice::Gateways]).into_inner()
    };
    let plain = refused(from("operator-a", plain)).await;
    assert!(plain.starts_with("plain_identifiers: "), "{plain}");
    for slices in [
        &[Slice::Workers, Slice::Spec][..],
        &[Slice::Leases, Slice::Spec],
    ] {
        assert_eq!(
            refused(snapshot(slices)).await,
            "slices: SLICE_SPEC is not served by a controller started with no spec source"
        );
    }
    let rows = pair.standby.get_snapshot(snapshot(&[Slice::Workers]));
    let rows = rows.await.expect("the rows").into_inner();
    assert_eq!(
        (
            rows.term,
            rows.generation,
            rows.workers.len(),
            rows.controller_id.as_str()
        ),
        (1, 0, 0, STANDBY)
    );
}

#[tokio::test]
async fn the_leader_refuses_a_snapshot_by_its_requests_field() {
    use proto::snapshot_request::Slice;

    let (_elector, _standing, control) = electing(true);
    let every = from("operator-a", proto::SnapshotRequest::default());
    let refused = control.get_snapshot(every).await.expect_err("refused");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::Unimplemented,
            "slices: SLICE_SPEC is not served by a controller started with no spec source"
        )
    );
    let plugins = control
        .get_snapshot(snapshot(&[Slice::Workers, Slice::Plugins]))
        .await
        .expect("the rows and the plugins")
        .into_inner();
    assert!(plugins.plugins.is_empty() && !plugins.truncated);
    let sessions = control
        .get_snapshot(snapshot(&[Slice::Workers, Slice::Sessions]))
        .await
        .expect_err("refused");
    assert_eq!(
        (sessions.code(), sessions.message()),
        (
            Code::InvalidArgument,
            "session_keys: SLICE_SESSIONS tells where the keys asked are pinned, and none is asked"
        )
    );
    let plain = proto::SnapshotRequest {
        plain_identifiers: true,
        ..snapshot(&[Slice::Workers]).into_inner()
    };
    let refused = control
        .get_snapshot(from("operator-a", plain))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::Unimplemented);
    assert!(
        refused.message().starts_with("plain_identifiers: "),
        "{}",
        refused.message()
    );

    let spec = control
        .get_snapshot(snapshot(&[Slice::Workers, Slice::Spec]))
        .await
        .expect_err("refused");
    assert_eq!(
        (spec.code(), spec.message()),
        (
            Code::Unimplemented,
            "slices: SLICE_SPEC is not served by a controller started with no spec source"
        )
    );
    let rows = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("the rows")
        .into_inner();
    assert_eq!((rows.term, rows.generation, rows.workers.len()), (1, 0, 0));
    assert_eq!(rows.spec, None);
}

/// Only requested keys pinned in the store engine's session table produce session rows.
#[tokio::test]
async fn the_leader_tells_where_an_asked_session_is_pinned() {
    use proto::snapshot_request::Slice;

    use crate::{
        document::spec::{Assignment, Recovery, RulePlaced},
        engine::{
            sticky_sessions::{SessionRule, SessionSides, SessionVerdict},
            view::{Session, WorkerId},
        },
    };

    let (_elector, _standing, control) = electing(true);
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 2,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: SessionSides::Any,
    };
    // A decision reads key 7, and its request is served on worker 5.
    let store = &control.shared.store;
    let read_at = store.micros(Instant::now());
    store.deciding(|world| {
        let table = world.spec().engine().sessions();
        table.lookup(Session::from_raw(7), read_at, &rule);
        table.dispatched(Session::from_raw(7), SessionVerdict::Pinned, WorkerId(5), 0);
    });

    let asking = proto::SnapshotRequest {
        session_keys: vec![9, 7],
        ..snapshot(&[Slice::Sessions]).into_inner()
    };
    let answer = control
        .get_snapshot(from("operator-a", asking))
        .await
        .expect("the sessions")
        .into_inner();
    let pins: Vec<_> = answer.sessions.iter().collect();
    let [pin] = pins.as_slice() else {
        panic!("one row, of the key that is pinned: {pins:?}");
    };
    assert_eq!((pin.key, pin.worker_id, pin.dp_rank), (7, 5, 0));
    assert!(pin.model.is_empty(), "{pin:?}");
    assert!(pin.idle_ms < 60_000, "{pin:?}");
    assert_eq!(answer.term, 1);
    assert!(answer.workers.is_empty() && !answer.truncated);
}

/// Before queuing for the single active snapshot, check leadership or sync and request fields.
#[tokio::test]
async fn a_snapshot_past_the_ones_that_wait_is_told_to_ask_again() {
    use proto::snapshot_request::Slice;

    let (_elector, _standing, control) = electing(true);
    let places = control.shared.readers.snapshots().fill();
    assert_eq!(places.len(), super::super::snapshot::SNAPSHOTS_WAITING + 1);
    let past = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect_err("no place is left");
    assert_eq!(
        (past.code(), past.message()),
        (
            Code::ResourceExhausted,
            "32 snapshots wait their turn: ask again later"
        )
    );
    let plain = proto::SnapshotRequest {
        plain_identifiers: true,
        ..snapshot(&[Slice::Workers]).into_inner()
    };
    let plain = control
        .get_snapshot(from("operator-a", plain))
        .await
        .expect_err("refused");
    assert_eq!(plain.code(), Code::Unimplemented);
    let sessions = control
        .get_snapshot(snapshot(&[Slice::Sessions]))
        .await
        .expect_err("refused");
    assert_eq!(sessions.code(), Code::InvalidArgument);
    let spec = control
        .get_snapshot(snapshot(&[Slice::Spec]))
        .await
        .expect_err("refused");
    assert_eq!(
        (spec.code(), spec.message()),
        (
            Code::Unimplemented,
            "slices: SLICE_SPEC is not served by a controller started with no spec source"
        )
    );
    drop(places);
    let rows = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("a place is free again");
    assert_eq!(rows.into_inner().term, 1);
    assert_eq!(control.shared.readers.snapshots().let_in(), 0);

    let (_elector, _standing, follower) = electing(false);
    let _places = follower.shared.readers.snapshots().fill();
    let refused = follower
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::Unavailable);
}

/// An unlimited read of all models takes the feed's cut. Keep it only while readers can share it.
#[tokio::test]
async fn a_snapshot_shares_the_feeds_cut_and_keeps_none_with_no_watch_open() {
    use proto::snapshot_request::Slice;

    let (_elector, _standing, control) = electing(true);
    let feed = control.shared.feed.clone();
    let told = async || {
        control
            .get_snapshot(snapshot(&[Slice::Workers]))
            .await
            .expect("the rows")
            .into_inner()
            .workers
            .len()
    };
    assert_eq!(told().await, 0);
    assert!(feed.kept().is_none(), "no reader can share the cut");

    let beside = control
        .shared
        .readers
        .snapshots()
        .place()
        .expect("a place is free");
    assert_eq!(told().await, 0);
    let cut = feed.kept().expect("a call is let in to share the cut");
    assert_eq!(told().await, 0);
    assert!(
        Arc::ptr_eq(&cut, &feed.kept().expect("still kept")),
        "one copy for the calls let in"
    );
    drop(beside);
    assert_eq!(told().await, 0);
    assert!(feed.kept().is_none(), "the last call out let it go");

    let gateways = Service::new(vec![Scope::Gateway], Arc::clone(&control.shared));
    let mut watching = gateways
        .watch_workers(from("gateway-a", proto::WatchWorkersRequest::default()))
        .await
        .expect("opened")
        .into_inner();
    tokio::time::timeout(Duration::from_secs(5), watching.next())
        .await
        .expect("a page within five seconds")
        .expect("the stream is open")
        .expect("a page, not a status");
    let cut = feed.kept().expect("the watch's cut is kept");
    assert_eq!(told().await, 0);
    assert!(
        Arc::ptr_eq(&cut, &feed.kept().expect("still kept")),
        "the snapshot shared the watch's cut"
    );

    // Registration advances the log. The next full snapshot refreshes the shared cut.
    let request = proto::RegisterWorkerRequest {
        spec: Some(proto::WorkerSpec {
            url: "grpc://10.0.0.5:8000".to_owned(),
            wire: proto::WireMode::Grpc as i32,
            role: proto::Role::Single as i32,
            models: vec!["model-a".to_owned()],
            ..Default::default()
        }),
        ..Default::default()
    };
    control
        .register_worker(from("operator-a", request))
        .await
        .expect("registered");
    assert_eq!(told().await, 1);
    let later = feed.kept().expect("the snapshot's cut is kept");
    assert!(!Arc::ptr_eq(&cut, &later), "a cut of the later place");
    assert_eq!(told().await, 1);
    assert!(
        Arc::ptr_eq(&later, &feed.kept().expect("still kept")),
        "one copy a write"
    );

    drop(watching);
    assert_eq!(told().await, 1);
    assert!(feed.kept().is_none(), "no watch can share the cut");
}

/// A lone limited or filtered read with no open watch avoids taking a cut of every row.
#[tokio::test]
async fn a_lone_snapshot_takes_a_cut_only_where_it_tells_every_row() {
    use proto::snapshot_request::Slice;

    use crate::{
        document::operator::snapshot::Rows,
        service::controller::snapshot::{asked, in_turn, read},
    };

    let (_elector, _standing, control) = electing(true);
    let feed = control.shared.feed.clone();
    let models = ["model-a", "model-a", "model-a", "model-b"];
    for (worker, model) in models.into_iter().enumerate() {
        let request = proto::RegisterWorkerRequest {
            spec: Some(proto::WorkerSpec {
                url: format!("grpc://10.0.0.{worker}:8000"),
                wire: proto::WireMode::Grpc as i32,
                role: proto::Role::Single as i32,
                models: vec![model.to_owned()],
                ..Default::default()
            }),
            ..Default::default()
        };
        control
            .register_worker(from("operator-a", request))
            .await
            .expect("registered");
    }
    let told = async |limit| {
        let mut request = snapshot(&[Slice::Workers]);
        request.get_mut().limit = limit;
        let answer = control
            .get_snapshot(request)
            .await
            .expect("the rows")
            .into_inner();
        (answer.workers.len(), answer.truncated)
    };
    // Use the route's turn so the reader count includes this call.
    let shares = async |limit, models: &[&str]| {
        let query = asked(proto::SnapshotRequest {
            slices: vec![i32::from(Slice::Workers)],
            models: models.iter().copied().map(str::to_owned).collect(),
            limit,
            ..Default::default()
        })
        .expect("a request this build serves");
        let shared = Arc::clone(&control.shared);
        let take = move || read(&query, &shared.readers, (&shared.objects, &shared.store));
        let rows = in_turn(&control.shared.readers, take)
            .await
            .expect("its turn");
        matches!(rows, Rows::Shared(_))
    };
    assert_eq!(told(1).await, (1, true));
    assert!(
        !shares(1, &[]).await,
        "a lone call for one row copied every row"
    );
    assert_eq!(told(0).await, (4, false));
    assert!(shares(0, &[]).await, "a call for every row takes the cut");
    assert!(feed.kept().is_none(), "no reader can share the cut");

    let mut request = snapshot(&[Slice::Workers]);
    request.get_mut().models = vec!["model-a".to_owned()];
    let answer = control
        .get_snapshot(request)
        .await
        .expect("the rows")
        .into_inner();
    assert_eq!((answer.workers.len(), answer.truncated), (3, false));
    assert!(
        !shares(0, &["model-a"]).await,
        "a lone call for its models took the cut"
    );

    // With two calls admitted, the first takes their shared cut regardless of its filters.
    let beside = control
        .shared
        .readers
        .snapshots()
        .place()
        .expect("a place is free");
    assert_eq!(told(1).await, (1, true));
    let theirs = feed.kept().expect("a call beside another takes their cut");
    assert_eq!(told(0).await, (4, false));
    assert!(
        Arc::ptr_eq(&theirs, &feed.kept().expect("still kept")),
        "one copy for the calls let in"
    );
    drop(beside);

    // An open watch can share a new cut even if it has none at the log head.
    assert_eq!(told(0).await, (4, false));
    assert!(feed.kept().is_none(), "the last call out let the cut go");
    let gateways = Service::new(vec![Scope::Gateway], Arc::clone(&control.shared));
    let watching = gateways
        .watch_workers(from("gateway-a", proto::WatchWorkersRequest::default()))
        .await
        .expect("opened");
    assert!(feed.kept().is_none(), "the watch's open took no cut");
    assert_eq!(told(1).await, (1, true));
    assert!(
        feed.kept().is_some(),
        "a call beside an open watch takes its cut, kept for the watch"
    );
    drop(watching);
}

/// Recheck leadership after waiting. The store may have passed the admission term.
#[tokio::test]
async fn a_snapshot_that_waited_through_a_later_take_is_told_to_retry() {
    use proto::snapshot_request::Slice;

    let (_elector, _standing, control) = electing(true);
    let control = Arc::new(control);
    let held = control.shared.readers.snapshots().hold().await;
    let mut calls = JoinSet::new();
    calls.spawn({
        let control = Arc::clone(&control);
        async move { control.get_snapshot(snapshot(&[Slice::Workers])).await }
    });
    let began = Instant::now();
    while control.shared.readers.snapshots().let_in() < 1 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "the call took no place"
        );
        tokio::task::yield_now().await;
    }
    control.shared.store.set_term(2);
    drop(held);
    let refused = calls
        .join_next()
        .await
        .expect("the one call")
        .expect("the call's task")
        .expect_err("a later take");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::TAKE_OVER)
    );
}

/// Even if the fence and store agree, compare their term with the admission term.
#[tokio::test]
async fn a_snapshot_that_waited_through_a_take_its_store_follows_is_told_to_retry() {
    use proto::snapshot_request::Slice;

    let (mut elector, _standing, control) = electing(true);
    let control = Arc::new(control);
    let held = control.shared.readers.snapshots().hold().await;
    let mut calls = JoinSet::new();
    calls.spawn({
        let control = Arc::clone(&control);
        async move { control.get_snapshot(snapshot(&[Slice::Workers])).await }
    });
    let began = Instant::now();
    while control.shared.readers.snapshots().let_in() < 1 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "the call took no place"
        );
        tokio::task::yield_now().await;
    }
    let now = Instant::now();
    assert!(elector.step_down(None, now).expect("the release"));
    assert_eq!(
        elector.tick(now).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    control.shared.store.set_term(2);
    assert_eq!(control.told_under(Instant::now()).ok(), Some((true, 2)));
    drop(held);
    let refused = calls
        .join_next()
        .await
        .expect("the one call")
        .expect("the call's task")
        .expect_err("a later take");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::TAKE_OVER)
    );
}

/// Drop the returned guard to release the admitted call for worker rows.
async fn waiting(standby: &Arc<Service>) -> (OwnedMutexGuard<()>, JoinSet<Answered>) {
    use proto::snapshot_request::Slice;

    let held = standby.shared.readers.snapshots().hold().await;
    let mut calls = JoinSet::new();
    calls.spawn({
        let standby = Arc::clone(standby);
        async move { standby.get_snapshot(snapshot(&[Slice::Workers])).await }
    });
    let began = Instant::now();
    while standby.shared.readers.snapshots().let_in() < 1 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "the call took no place"
        );
        tokio::task::yield_now().await;
    }
    (held, calls)
}

/// Recheck the followed term after waiting so a term 1 header cannot cover term 2 rows.
#[tokio::test]
async fn a_standbys_snapshot_that_waited_through_a_terms_start_is_told_to_retry() {
    let mut pair = Pair::new(false);
    pair.follow();
    let (held, mut calls) = waiting(&pair.standby).await;
    let now = Instant::now();
    assert!(pair.leading.step_down(None, now).expect("the release"));
    assert_eq!(
        pair.leading.tick(now).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    pair.leader.shared.store.set_term(2);
    pair.follow();
    let stands = pair.standby.told_under(Instant::now());
    assert_eq!(stands.ok(), Some((false, 2)));
    drop(held);
    let refused = calls
        .join_next()
        .await
        .expect("the one call")
        .expect("the call's task")
        .expect_err("a term's start");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::TERM_STARTED)
    );
}

/// A synced standby that takes the lease and enters the new term during the wait reports takeover.
#[tokio::test]
async fn a_standbys_snapshot_that_waited_through_its_own_take_is_told_to_retry() {
    let mut pair = Pair::new(false);
    pair.follow();
    let (held, mut calls) = waiting(&pair.standby).await;
    let now = Instant::now();
    pair.candidate.lead_at(now);
    assert!(pair.candidate.step_down(None, now).expect("the release"));
    assert_eq!(
        pair.candidate.tick(now).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    pair.standby.shared.store.set_term(2);
    let stands = pair.standby.told_under(Instant::now());
    assert_eq!(stands.ok(), Some((true, 2)));
    drop(held);
    let refused = calls
        .join_next()
        .await
        .expect("the one call")
        .expect("the call's task")
        .expect_err("a take");
    assert_eq!(
        (refused.code(), refused.message()),
        (Code::Unavailable, super::super::TAKE_OVER)
    );
}

/// The header must name the term at admission.
#[tokio::test]
async fn a_snapshot_under_a_second_take_names_the_second_term() {
    use proto::snapshot_request::Slice;

    let (mut elector, _standing, control) = electing(true);
    let first = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("a snapshot")
        .into_inner();
    assert_eq!(first.term, 1);
    let now = Instant::now();
    assert!(elector.step_down(None, now).expect("the release"));
    assert_eq!(
        elector.tick(now).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    control.shared.store.set_term(2);
    let second = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("a snapshot")
        .into_inner();
    assert_eq!(second.term, 2);
}

#[tokio::test]
async fn a_snapshot_tells_a_rows_age_at_the_call() {
    use proto::snapshot_request::Slice;

    let (_elector, _standing, control) = electing(true);
    let spec = proto::WorkerSpec {
        url: "grpc://10.0.0.5:8000".to_owned(),
        wire: proto::WireMode::Grpc as i32,
        role: proto::Role::Single as i32,
        models: vec!["model-a".to_owned()],
        ..Default::default()
    };
    let request = proto::RegisterWorkerRequest {
        spec: Some(spec),
        ..Default::default()
    };
    let before = Instant::now();
    control
        .register_worker(from("operator-a", request))
        .await
        .expect("registered");
    let admitted = Instant::now();
    tokio::time::sleep(Duration::from_millis(20)).await;
    let asked = Instant::now();
    let answer = control
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect("a snapshot")
        .into_inner();
    let told = Instant::now();
    let [row] = answer.workers.as_slice() else {
        panic!("one row: {answer:?}");
    };
    // Bound age by pairing the earliest admission with the latest read and vice versa.
    let age = u128::from(row.admitted_age_ms);
    let least = asked.duration_since(admitted).as_millis();
    let most = told.duration_since(before).as_millis();
    assert!(
        (least..=most).contains(&age),
        "an age of {age} ms, outside {least} to {most} ms"
    );
}

/// Health bits must match the decision's worker object even here, with no report to sample.
#[tokio::test]
async fn the_leader_serves_the_health_and_the_loads_of_its_rows() {
    use proto::snapshot_request::Slice;

    use crate::engine::view::WorkerId;

    let (mut elector, _standing, service) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    let spec = proto::WorkerSpec {
        url: "grpc://10.0.0.5:8000".to_owned(),
        wire: proto::WireMode::Grpc as i32,
        role: proto::Role::Single as i32,
        models: vec!["model-a".to_owned()],
        ..Default::default()
    };
    let request = proto::RegisterWorkerRequest {
        spec: Some(spec),
        ..Default::default()
    };
    service
        .register_worker(from("operator-a", request))
        .await
        .expect("registered");
    let slices = [Slice::Workers, Slice::Health, Slice::Loads];
    let registered = service
        .get_snapshot(snapshot(&slices))
        .await
        .expect("served")
        .into_inner();
    let [row] = registered.workers.as_slice() else {
        panic!("one row: {:?}", registered.workers);
    };
    let [health] = registered.health.as_slice() else {
        panic!("one health row: {:?}", registered.health);
    };
    assert_eq!(
        (health.worker_id, health.health, health.vetoing_gateways),
        (row.id, 0, 0),
        "registered and not ready"
    );
    assert!(registered.loads.is_empty() && !registered.truncated);

    let shared = &service.shared;
    shared
        .objects
        .connect_row(&shared.store, WorkerId(row.id), row.revision);
    let object = shared.objects.registry().get_by_url(&row.url);
    assert!(object.expect("an object").set_overloaded(true));
    let judged = service
        .get_snapshot(snapshot(&[Slice::Health]))
        .await
        .expect("served")
        .into_inner();
    let [health] = judged.health.as_slice() else {
        panic!("one health row: {:?}", judged.health);
    };
    let bits = proto::HealthFlag::Healthy as u32 | proto::HealthFlag::Overloaded as u32;
    assert_eq!((health.worker_id, health.health), (row.id, bits));
    assert!(judged.workers.is_empty() && judged.loads.is_empty());
}

/// The presence table supplies the gateway name for a lease in flight.
#[tokio::test]
async fn the_leader_serves_the_leases_in_flight() {
    use proto::snapshot_request::Slice;

    use crate::{
        engine::view::WorkerId,
        service::controller::principal::gateway_id,
        store::{LeaseRecord, LeaseState, PickRecord},
        tracking::lease::Lease,
    };

    let (mut elector, _standing, service) = service_alone(&[Scope::Control]);
    let now = Instant::now();
    elector.lead_at(now);
    let shared = &service.shared;
    shared.store.set_term(1);
    let gateway = gateway_id("gateway-a");
    let _seat = shared
        .gateways
        .welcome(gateway, "gateway-a", 1, now)
        .expect("the table takes the Hello");
    let record = LeaseRecord {
        lease: Lease::default(),
        gateway,
        request: 7,
        target: WorkerId(5),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + Duration::from_secs(5),
        state: LeaseState::ISSUED,
    };
    let issued = shared.store.issue_decided(record, |_| ());
    let lease = issued.expect("minted under the term");
    let answer = service
        .get_snapshot(snapshot(&[Slice::Leases]))
        .await
        .expect("served")
        .into_inner();
    let [row] = answer.leases.as_slice() else {
        panic!("one row: {:?}", answer.leases);
    };
    assert_eq!(
        (row.gateway_id.as_str(), row.worker_id, row.dispatched),
        ("gateway-a", 5, false)
    );
    let told = row.lease.as_ref().map(|told| (told.id, told.term));
    assert_eq!(told, Some((lease.id.0, 1)));
    assert_eq!(row.request_id, 7_u64.to_be_bytes());
    assert!(answer.workers.is_empty() && answer.health.is_empty() && !answer.truncated);
}

/// A `Hello` without locality leaves the zone empty.
#[tokio::test]
async fn the_leader_serves_the_gateways_it_holds() {
    use proto::snapshot_request::Slice;

    use crate::service::controller::principal::gateway_id;

    let (mut elector, _standing, service) = service_alone(&[Scope::Control]);
    let now = Instant::now();
    elector.lead_at(now);
    let shared = &service.shared;
    shared.store.set_term(1);
    let (zoned, plain) = (gateway_id("gateway-a"), gateway_id("gateway-b"));
    let locality = proto::Locality {
        zone: "zone-1".to_owned(),
        ..proto::Locality::default()
    };
    let _seat = shared
        .welcome_hello(zoned, "gateway-a", (3, Some(&locality)), 1, now)
        .expect("the table takes the Hello");
    let _other = shared
        .welcome_hello(plain, "gateway-b", (2, None), 1, now)
        .expect("the table takes the Hello");
    let _open = shared.streams.opened(zoned);
    let answer = service
        .get_snapshot(snapshot(&[Slice::Gateways]))
        .await
        .expect("served")
        .into_inner();
    let row = |name: &str, streams: u32, zone: &str, protocol: u32| proto::GatewayRow {
        gateway_id: name.to_owned(),
        acknowledged_generation: 0,
        decide_streams: streams,
        leases: 0,
        zone: zone.to_owned(),
        idle_ms: 0,
        protocol,
    };
    assert_eq!(
        answer.gateways,
        [row("gateway-a", 1, "zone-1", 3), row("gateway-b", 0, "", 2)]
    );
    assert!(answer.workers.is_empty() && answer.leases.is_empty() && !answer.truncated);
}

#[tokio::test]
async fn the_leader_serves_its_cache_indexs_summary() {
    use proto::snapshot_request::Slice;
    use smg_worker::kv_events::port::BatchOutcome;

    use crate::{
        store::{Registrant, Signals, WorkerFacts},
        worker_host::tests::stored_chain,
    };

    let (mut elector, _standing, service) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    let shared = &service.shared;
    shared.store.set_term(1);
    let asking = |key: &str| {
        let signals = Signals {
            events: true,
            ..Signals::default()
        };
        let facts = WorkerFacts {
            key: key.to_owned(),
            engine: key.to_owned(),
            incarnation: 1,
            models: vec!["model-a".to_owned()],
            dp_size: 1,
            signals,
            ..WorkerFacts::default()
        };
        let written = shared
            .objects
            .upsert(&shared.store, facts, Registrant::Control);
        written.expect("the store takes the write").id()
    };
    let heard = asking("grpc://10.0.0.5:8000");
    let _quiet = asking("grpc://10.0.0.6:8000");
    let tables = shared.objects.kv_tables().expect("the replica's tables");
    let stored = stored_chain(&tables, heard, 1, &[1, 2]);
    assert_eq!(stored, BatchOutcome::Applied);
    let answer = service
        .get_snapshot(snapshot(&[Slice::KvIndex]))
        .await
        .expect("served")
        .into_inner();
    let summed = proto::KvIndexSummary {
        blocks: 2,
        workers: 2,
        ranks_live: 1,
        ranks_resyncing: 0,
        models: 1,
    };
    assert_eq!(answer.kv_index, Some(summed));
    assert!(answer.workers.is_empty() && answer.gateways.is_empty() && !answer.truncated);
}
