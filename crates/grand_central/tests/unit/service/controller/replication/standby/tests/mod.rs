use std::{future::pending, io, net::SocketAddr};

use parking_lot::Mutex;
use tokio::{net::TcpListener, task::JoinSet};
use tonic::{
    transport::{server::TcpIncoming, Error as Transport, Server},
    Response, Streaming,
};

use super::*;
use crate::{
    document::spec::Pairing,
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::{
            decision_slots::tests::{followed, frame_for, holder, lent_pick, preset, written},
            replication::{
                election::LeasePlace,
                journaled,
                tests::{journaled_from, parts},
                Replication, Wakes,
            },
            workers::worker_objects::{FoundDial, WorkerObjects},
        },
        elector::{ElectionSettings, Elector, TickOutcome},
        proto::grand_central_server::{GrandCentral, GrandCentralServer},
        replication::{Entry, Event},
    },
    stages::registry,
    store::{WorkerFacts, WorkerStatus},
    worker_host::tests::lay_standing,
};

mod apply;
mod ends;
mod lag;
mod rejoin;
mod stream;
mod sync_ends;
mod takes;

impl Lag {
    /// Age of the last kept head frame, regardless of take. `None` if there is no frame.
    pub(in crate::service::controller) fn age(&self, now: Instant) -> Option<Duration> {
        self.kept(now).map(|(age, _)| age)
    }

    fn synced(&self, now: Instant) -> bool {
        self.read(now).is_some_and(|(_, lapse)| lapse.synced())
    }

    pub(in crate::service::controller) fn within(&self) -> Duration {
        self.within
    }
}

impl Follower {
    pub(in crate::service::controller::replication) fn place_with_take(
        &self,
    ) -> (Position, Option<Take>) {
        self.log.place_with_take()
    }

    pub(in crate::service::controller::replication) fn note_restored(
        &self,
        at: Position,
        batch: &proto::ReplicationBatch,
    ) {
        if batch.acquired_term == at.term {
            if let Some((take, _)) = Take::stated(
                batch.acquired_by.clone(),
                batch.acquired_at_micros,
                batch.acquired_term,
            ) {
                self.log.note_take(at.term, Some(at), true, take);
            }
        }
    }
}

impl LagWriter {
    pub(in crate::service::controller) fn follow_take(&self, take: &Take, term: u64) {
        self.lag.turning(|takes| {
            takes.stream = Some((take.clone(), term));
            self.lag.clear_frame()
        });
    }

    pub(in crate::service::controller) fn of_one_take(&self) {
        let take = Take {
            holder: "leader@case".to_owned(),
            stamp: 1,
        };
        self.lag.takes.lock().lease = Some((take.clone(), 1));
        self.follow_take(&take, 1);
    }

    fn lag(&self) -> &Arc<Lag> {
        &self.lag
    }
}

type Replica = (Arc<MemoryStore>, Arc<Log>);

fn replica() -> Replica {
    let (store, log, _) = journaled(&LeasePlace::File("shared".into()), 1);
    (store, log)
}

fn start(log: &Log) -> Position {
    log.first().expect("every write is retained")
}

fn facts(key: &str, incarnation: u64) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation,
        models: vec!["m".to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        ..WorkerFacts::default()
    }
}

/// Snapshot pages hold 128 rows, so the extra row forces a second part.
fn a_page_and_one(leader: &MemoryStore) {
    for n in 0..129 {
        leader.upsert(facts(&format!("http://w{n:03}:8000"), 1));
    }
}

fn entries(log: &Log, mut place: Position) -> Vec<Entry> {
    let (mut all, mut out) = (Vec::new(), Vec::new());
    loop {
        log.read(place, 64, &mut out).expect("the place is held");
        let Some(last) = out.last() else {
            return all;
        };
        place = last.at;
        all.append(&mut out);
    }
}

fn batch(entry: &Entry) -> proto::ReplicationBatch {
    batch_of(std::slice::from_ref(entry), entry.at.seq)
}

fn stamped(
    mut batch: proto::ReplicationBatch,
    holder: &str,
    stamp: u64,
    term: u64,
) -> proto::ReplicationBatch {
    batch.acquired_by = holder.to_owned();
    batch.acquired_at_micros = stamp;
    batch.acquired_term = term;
    batch
}

fn batch_of(entries: &[Entry], head: u64) -> proto::ReplicationBatch {
    proto::ReplicationBatch {
        first_seq: entries[0].at.seq,
        term: entries[0].at.term,
        events: entries.iter().map(worker_wire::replication).collect(),
        resync_required: false,
        snapshot: None,
        head_seq: head,
        acquired_at_micros: 0,
        acquired_by: String::new(),
        acquired_term: 0,
    }
}

fn follow(follower: &Follower, leader: &Log, now: Instant) {
    let place = match follower.place() {
        nothing if nothing == Position::default() => start(leader),
        place => place,
    };
    for entry in entries(leader, place) {
        assert_eq!(follower.apply(&batch(&entry), now), Ok(()), "{entry:?}");
    }
}

type Held = (
    Position,
    u64,
    Vec<(WorkerId, WorkerFacts, WorkerStatus, u64)>,
    u64,
);

fn stated(cut: StoreCheckpoint, store: &MemoryStore) -> Held {
    let rows = cut.rows.into_iter();
    let rows = rows.map(|row| (row.id, row.facts, row.status, row.revision));
    (cut.at, cut.epoch, rows.collect(), store.term())
}

fn held(store: &MemoryStore) -> Held {
    stated(store.checkpoint(), store)
}

/// The standby's applier writes rows through the holder. Its store does not retain them.
fn held_by(follower: &Follower) -> Held {
    let cut = follower.objects.checkpoint(&follower.store);
    stated(cut, &follower.store)
}

/// The term at the cut must match the term acquired by the test elector.
fn snapshot((store, log): &Replica, at: Instant) -> Vec<proto::ReplicationBatch> {
    let mut elector = Elector::alone("controller-0@10.0.0.7:30100", ElectionSettings::default())
        .expect("the default settings are in order");
    let Ok(TickOutcome::Acquired { term }) = elector.tick(at) else {
        panic!("a free lease is taken at the first tick");
    };
    // Populate the holder for the cut because the test writes directly to the leader's store.
    let cut_from = holder(store);
    lay_standing(&cut_from, store);
    let cut = Replication::new(
        Arc::clone(store),
        Arc::clone(log),
        elector.fence(),
        cut_from,
        Wakes::none(),
    )
    .cut(term)
    .expect("a cut");
    parts(cut, at)
}

fn led() -> Replica {
    let leader = replica();
    leader.0.set_term(1);
    leader.0.upsert(facts("http://a:8000", 1));
    leader
}

fn door((store, _): &Replica) -> Arc<Generations> {
    let catalog = Arc::new(registry::StageRegistry::builtin());
    Arc::new(Generations::new(Arc::clone(store), catalog))
}
