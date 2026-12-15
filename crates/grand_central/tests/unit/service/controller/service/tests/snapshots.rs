//! The operators' snapshot: what the leader serves, what a standby that is
//! synced with its log serves, what each refuses, and how a snapshot takes
//! its turn among the feed's readers.

use tokio::sync::OwnedMutexGuard;
use tonic::{Response, Status};

use super::*;
use crate::service::{
    controller::workers::worker_wire, proto::replication_event::Event as Sent, replication::Event,
};

/// What a `GetSnapshot` call answers.
type Answered = Result<Response<proto::Snapshot>, Status>;

/// A `GetSnapshot` call from `operator-a` for `slices`.
fn snapshot(slices: &[proto::snapshot_request::Slice]) -> Request<proto::SnapshotRequest> {
    from(
        "operator-a",
        proto::SnapshotRequest {
            slices: slices.iter().map(|slice| i32::from(*slice)).collect(),
            ..Default::default()
        },
    )
}

/// The name a standby of these cases answers under: not its leader's.
const STANDBY: &str = "controller-2";

/// A leader of term 1 and a standby under a name of its own, each a
/// control listener's service over an election no case outlasts. The
/// standby never took the lease: its last look saw `controller-1` hold it
/// under term 4, and it applied no frame of a leader's yet.
struct Pair {
    /// The leader's candidate, for a case that takes its lease again.
    leading: Elector,
    leader: Service,
    /// The standby's candidate, for a case in which it takes the lease.
    candidate: Elector,
    standby: Arc<Service>,
    /// The one writer of the lag the standby's state reads.
    lag: LagWriter,
    _sights: [watch::Sender<ElectionObservation>; 2],
}

impl Pair {
    /// The two. Where `sourced`, each has the same file's document as its
    /// spec source, read at its own start: `LEAST_LOAD`.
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

    /// The standby applies what its leader's log holds past its own place,
    /// an entry a batch, as the leader's stream sends each: a generation
    /// with the document the leader's door holds for it at the send. It
    /// stands synced behind the last.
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

/// The operators' snapshot on the leader, under a spec store: the
/// header, the rows as an operator reads them and the spec's status. A
/// row registered under a URL with userinfo is told by the id and the
/// revision a patch names, its address without the userinfo. The status
/// lists the generation a rollback can name. A slice that was not asked
/// for is absent, and the answer names no place of the log.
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
    // The snapshot tells the row to any operator: by what a patch names
    // it, and without the userinfo.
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
    // Redacted, and no base a standby starts from.
    assert_eq!(
        (
            answer.replication_seq,
            answer.replication_term,
            answer.membership_epoch
        ),
        (0, 0, 0)
    );
    assert!(answer.ids.is_none() && answer.documents.is_empty());

    // One slice asked for: the other is absent.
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

/// A replica that does not lead and is not synced with a leader's log
/// serves no snapshot: it refuses as it refuses a watch's open, in the
/// same words and with the `NotLeader` that names the holder, before it
/// reads the request's fields. A replica that follows no leader refuses
/// so, and a standby whose sync is forgotten refuses so again.
#[tokio::test]
async fn a_replica_that_is_not_synced_serves_no_snapshot() {
    use proto::snapshot_request::Slice;

    let refuses = async |control: &Service| {
        for request in [
            snapshot(&[Slice::Workers, Slice::Spec]),
            // A slice no standby serves: the sync is read first.
            snapshot(&[Slice::Gateways]),
            snapshot(&[Slice::KvIndex]),
            // A request no leader serves either: the sync is read first.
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
    // The lease names another leader's term: the standby's loop forgets
    // the sync, and the next call is refused until that leader's frame.
    pair.lag.forget();
    refuses(&pair.standby).await;
}

/// A standby that is synced with its leader's log answers four slices
/// under its own name. The worker rows and the spec's status are its
/// leader's, row for row and field for field, as the log told them. The
/// header's term is the one its store follows, which the log told it:
/// its last look at the lease saw term 4, and the header says 1. The
/// cache index's summary is of its own tables: it tells the blocks its
/// own streams wrote, which its leader's tables do not hold. The plugins
/// are the ones its own catalog was handed: none in these cases.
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
    // The rows but for their ages: each replica tells an age by its own
    // clock.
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
    // No base a standby starts from, as on the leader, and no slice that
    // was not asked.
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

/// A standby holds none of its leader's own state: the health of the
/// workers, their load reports, the leases in flight and the gateways.
/// Read off its own objects, each would say that all is well: workers
/// nobody there observed, and no report, no lease and no session. So a
/// synced standby refuses a request that names one, whole and by the
/// slices' names, with the `NotLeader` that names the holder: no slice is
/// answered beside a refused one. A request that names no slice asks the
/// four, and is refused so. Its leader serves the four, and it serves the
/// request that names no slice: every slice, and no session row where no
/// key is stated.
#[tokio::test]
async fn a_synced_standby_refuses_its_leaders_own_state_by_the_slices_names() {
    use proto::snapshot_request::Slice;

    let pair = Pair::new(true);
    pair.follow();
    let all = "SLICE_HEALTH, SLICE_LOADS, SLICE_LEASES, SLICE_GATEWAYS";
    let cases: [(&[Slice], &str); 8] = [
        // No slice named is every slice: the four among them.
        (&[], all),
        (&[Slice::Health], "SLICE_HEALTH"),
        (&[Slice::Loads], "SLICE_LOADS"),
        (&[Slice::Leases], "SLICE_LEASES"),
        (&[Slice::Gateways], "SLICE_GATEWAYS"),
        // Beside slices a standby serves: the request is refused whole.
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

/// The sessions' pins are a leader's own state too: no entry of the log
/// carries one, and a standby's table holds none of its leader's. So a
/// synced standby refuses a request that asks keys of the sessions slice,
/// whole and by the slice's name, and its leader answers the same request.
/// The request's own rule comes first there too: the slice named with no
/// key is refused by `session_keys`, in the leader's words. A request that
/// names no slice and states a key asks the sessions beside the rest of
/// its leader's state.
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
        // Beside a slice a standby serves: the request is refused whole.
        (&[Slice::Workers, Slice::Sessions], "SLICE_SESSIONS"),
        // Beside another slice of its leader's, in the contract's order.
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

/// A synced standby reads the request's own rules first, as a leader
/// does, and answers each in the leader's words: identifiers in clear,
/// and the spec slice of a controller with no spec source, which a
/// request that names no slice asks too. Each comes ahead of the
/// standby's own refusal, where the request asks a slice of its leader's
/// state too. Its plugins are its own to tell.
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
    // No spec source: the spec slice is refused by its name, and the rows
    // are served.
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

/// On the leader a snapshot is refused by its request's fields:
/// identifiers in clear, and the sessions slice named with no key. A
/// leader with no spec source serves its rows and its plugins, and
/// refuses the spec slice by its name. So it refuses a request that names
/// no slice, which asks the spec's status too.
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

    // No spec source: the rows alone.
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

/// The leader's snapshot tells where an asked session is pinned, by the
/// session table of its store's engine: one row for the key's pin, and
/// none for a key that table does not hold. The rows alone are told.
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

/// One snapshot is taken at a time, and no more calls are let in than
/// the turn has places: the call past them is told to ask again. A call
/// refused by the lead or by its request's field takes no place.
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
    // A request refused by its field is refused by it, with no place.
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
    // So is the spec slice of a controller with no spec source: the
    // source is read ahead of the turn.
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

    // A replica that does not lead refuses by its lead, places or none.
    let (_elector, _standing, follower) = electing(false);
    let _places = follower.shared.readers.snapshots().fill();
    let refused = follower
        .get_snapshot(snapshot(&[Slice::Workers]))
        .await
        .expect_err("refused");
    assert_eq!(refused.code(), Code::Unavailable);
}

/// A snapshot that states no limit and no models reads the rows as a
/// watch's start does. It shares the cut the feed keeps at the log's
/// head and keeps the one it takes, so calls one behind another copy
/// the rows once a write, and the call behind a write tells it. The
/// last call out lets the cut go where no watch is open: a lone call's
/// cut goes with it, and a call beside another that is let in keeps it
/// for that one.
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
    // No watch is open: the lone call's cut goes with it.
    assert_eq!(told().await, 0);
    assert!(feed.kept().is_none(), "no reader can share the cut");

    // Another call is let in beside it: the cut stays for that one, the
    // next call shares it, and the last call out lets it go.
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

    // A watch is open: the snapshot shares the cut its start took.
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

    // A write moves the log past that cut: the next snapshot tells the
    // row and keeps the cut it took, and the call behind it shares it.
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

    // The last watch leaves, and the next snapshot keeps no cut.
    drop(watching);
    assert_eq!(told().await, 1);
    assert!(feed.kept().is_none(), "no watch can share the cut");
}

/// A lone call with no watch open that states a limit or its models
/// takes no cut of every row: it reads the rows it may tell. One that
/// states neither would copy every row anyway, so it takes the feed's
/// cut, which a call let in while it runs shares. Beside another call
/// each takes the cut the two share, once: the first of them takes it,
/// whatever it states. So does a call beside an open watch, where no cut
/// stands at the log's head: the watch can share it.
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
    // The road a lone call's rows come by: whether its take shares the
    // feed's cut. The take runs in the route's own turn, so the call
    // holds its place among the readers as a call through the route does.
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

    // A lone call for one model with no limit reads that model's rows
    // alone, and takes no cut.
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

    // Another call is let in beside it: the call for one row takes the
    // cut the two share, and the call behind it shares that one.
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

    // A watch is open, and no cut stands at the log's head: the call
    // for one row takes the cut the watch can share, and keeps it.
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

/// A snapshot that waited its turn through a later take of the lease is
/// told to retry: the lead is read again behind the wait, and no answer
/// is told under a term the store has since passed.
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
    // The call is let in and waits behind the held turn.
    let began = Instant::now();
    while control.shared.readers.snapshots().let_in() < 1 {
        assert!(
            began.elapsed() < Duration::from_secs(20),
            "the call took no place"
        );
        tokio::task::yield_now().await;
    }
    // The store is told a later take than the call was admitted under.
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

/// A snapshot admitted under one term waits its turn while the replica
/// gives its lease up and takes it again, its store told the new term.
/// The fence and the store both stand in the later term: the lead read
/// again names a term, and it is not the call's, so the compare itself
/// tells the call to retry.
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

/// One call for the worker rows of `standby`, let in and waiting behind a
/// held turn: the turn, to let go, and the call's task.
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

/// A standby's header and its rows are of one moment. A snapshot admitted
/// while the standby's store follows term 1 waits its turn, and its
/// leader gives the lease up and takes it again: the log tells the start
/// of term 2, and the standby applies it under the wait. The standing is
/// read again behind the wait: no header names term 1 over rows that
/// were read under term 2, and the call is told to retry.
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

/// A snapshot admitted on a synced standby waits its turn while that
/// replica takes the lease, its store told the new term. The standing
/// read again behind the wait is a leader's, and not the call's: the call
/// is told to retry, in the words of a take.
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

/// The snapshot's header names the term its call was admitted under,
/// whichever term that is. A replica that gave its lease up and took it
/// again leads its second term, its store told it: the header that named
/// one names two.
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

/// A row's age in the snapshot is its age at the call. A worker is
/// registered, a moment passes and the snapshot is asked for: the age it
/// tells lies between the two spans the case measures around it.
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
    // The row was admitted between `before` and `admitted`, and the
    // snapshot read its clock between `asked` and `told`.
    let age = u128::from(row.admitted_age_ms);
    let least = asked.duration_since(admitted).as_millis();
    let most = told.duration_since(before).as_millis();
    assert!(
        (least..=most).contains(&age),
        "an age of {age} ms, outside {least} to {most} ms"
    );
}

/// The leader serves the health and the loads of the rows its door
/// registered, each under its worker row's id. A worker made ready and
/// under an overload verdict reads both bits, as a decision reads its
/// object. The load monitor holds no report here: no sample is told.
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

/// The leader serves the leases in flight on its store's files: a lease
/// a decision of its term issued, under the name its presence table holds
/// of the lease's gateway. The slices that are not asked stay empty.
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

/// The leader serves the gateways it holds, by name: each under the
/// protocol and the zone its `Hello` said, with the decide streams it
/// holds open. A `Hello` that states no locality leaves the zone empty.
/// The slices that are not asked stay empty.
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

/// The leader serves its cache index's summary: the blocks its workers'
/// cache events wrote, the rows that write them, and the rows heard from.
/// The slices that are not asked stay empty.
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
