//! Store ingress contracts. Tests read rows and snapshots through [`MemoryStore`] itself.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    sync::{
        atomic::{AtomicU32, Ordering},
        mpsc, Arc, Mutex,
    },
    time::{Duration, Instant},
};

use super::{
    identity, identity_of, AtWork, DecodeMark, DecodeSide, GatewayId, Hand, Journal, LeaseRecord,
    LeaseRefused, LeaseState, LookOutcome, MembershipChange, MemoryStore, PickRecord, Position,
    Sides, StoreSnapshot, VetoWrite, WorkerFacts, WorkerPatch, WorkerRow, WorkerStatus,
};
use crate::{
    document::spec,
    engine::{
        decision::{self, Target, Targets},
        decision_engine::DecodeRefused,
        decision_slot::DecisionSlot,
        demands::DemandFacts,
        sticky_sessions::SessionVerdict,
        view::{fingerprint, Role, Session, WorkerId},
    },
    service::replication::Log,
    tracking::{
        lease::{
            Dispatch, Lease, LeaseId, Membership, Outcome, ReleaseReason, Said, Side,
            TransportClass, DISPATCH_TTL,
        },
        HostCount,
    },
};

mod counts;
mod deciders;
mod gateways;
mod host_count;
mod late;
mod leases;
mod pairs;
pub(crate) mod pins;
mod snapshots;
mod turn;
mod workers;

fn facts(key: &str, incarnation: u64) -> WorkerFacts {
    WorkerFacts {
        key: key.to_string(),
        engine: key.to_string(),
        incarnation,
        models: vec!["m".to_string()],
        dp_size: 1,
        max_running: Some(4),
        ..WorkerFacts::default()
    }
}

fn ready(store: &MemoryStore, key: &str) -> WorkerId {
    let id = store.upsert(facts(key, 1)).id();
    let revision = store.row(id).expect("the row").revision;
    store
        .set_status(id, WorkerStatus::Ready, revision)
        .expect("ready");
    id
}

/// Defaults to worker 7 and a one-second dispatch deadline. `chosen_pair` uses `DISPATCH_TTL`.
fn lease(gateway: GatewayId, id: u64, term: u64, now: Instant) -> LeaseRecord {
    LeaseRecord {
        lease: Lease {
            id: LeaseId(id),
            ..Lease::default()
        },
        gateway,
        request: id,
        target: WorkerId(7),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term,
        issued_at: now,
        dispatch_deadline: now + Duration::from_secs(1),
        state: LeaseState::ISSUED,
    }
}

/// The manual preset pins keys for `ttl_s` seconds and sweeps every `sweep_s` seconds.
fn manual_ruled(generation: u64, ttl_s: u32, sweep_s: u32) -> spec::AppliedSpec {
    use crate::document::spec::{AppliedSpec, PolicySpec};

    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    document.generation = generation;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the preset's rule");
    (rule.ttl_s, rule.sweep_s) = (ttl_s, sweep_s);
    AppliedSpec::validate(&document).expect("the document validates")
}

/// Pass the leader's latest change through the same entry as standby appliers and gateway watchers.
fn followed(leader: &MemoryStore, follower: &MemoryStore, change: MembershipChange) {
    let row = match change {
        MembershipChange::Registered { id } | MembershipChange::Replaced { new: id, .. } => {
            leader.row(id)
        }
        _ => None,
    };
    let epoch = MemoryStore::epoch(leader);
    follower.follow(Position::default(), epoch, change, row);
    assert_eq!(MemoryStore::epoch(follower), epoch, "the change landed");
}

/// What the leases on file book on each of `workers`, in their order.
fn booked(store: &MemoryStore, workers: &[WorkerId]) -> Vec<u32> {
    let rows = in_flight(store);
    let count = |id: &WorkerId| {
        rows.iter()
            .find(|(row, _)| row == id)
            .map(|(_, count)| *count)
    };
    workers.iter().map(|id| count(id).unwrap_or(0)).collect()
}

/// `decodes` must start with the selected worker, followed by its alternates.
fn pair(
    id: u64,
    prefill: WorkerId,
    decodes: &[WorkerId],
    now: Instant,
) -> (LeaseRecord, DecodeSide) {
    let mut targets = Targets::new();
    for &decode_id in decodes {
        let pair = decision::Pair {
            decode_id,
            ..Default::default()
        };
        targets.push(Target {
            id: prefill,
            pair: Some(pair),
            ..Target::default()
        });
    }
    let mut record = booking(GatewayId(1), id, prefill, now);
    record.lease.side = Side::Prefill;
    record.picked = PickRecord::of(&targets);
    let decode = DecodeSide {
        picked: PickRecord::of_decodes(&targets),
        ..decode_side(decodes[0])
    };
    (record, decode)
}

fn issue_pair(
    leases: &MemoryStore,
    (record, decode): (LeaseRecord, DecodeSide),
) -> Result<(), LeaseRefused> {
    leases.issue_pair(record, decode)
}

fn on(side: Side, index: u8) -> Dispatch {
    Dispatch {
        target_index: index,
        side,
        ..Dispatch::default()
    }
}

fn done(side: Side) -> Outcome {
    Outcome {
        side,
        served: WorkerId(0),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    }
}

fn chosen_pair(
    id: u64,
    prefill: WorkerId,
    decodes: &[WorkerId],
    now: Instant,
) -> (LeaseRecord, DecodeSide) {
    let (mut record, mut decode) = pair(id, prefill, decodes, now);
    record.dispatch_deadline = now + DISPATCH_TTL;
    decode.state = LeaseState::Chosen;
    (record, decode)
}

/// One worker's in-flight count, updated through the store's [`HostCount`] handle.
#[derive(Default)]
struct Tally(AtomicU32);

impl HostCount for Tally {
    fn booked(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn freed(&self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

thread_local! {
    /// The last answer on this thread lets [`booked_on`] read the handle it requested.
    static ANSWERED: RefCell<Option<Arc<Tally>>> = const { RefCell::new(None) };
}

/// This host keeps one count per worker ID from first lookup until the store drops.
/// A returning ID includes outstanding leases from its previous life. A host that counts
/// on worker objects starts a new count on the new object.
fn hosted(store: MemoryStore) -> MemoryStore {
    let counts: Mutex<HashMap<WorkerId, Arc<Tally>>> = Mutex::default();
    let kept = store.counted_by(move |id| {
        let mut counts = counts.lock().expect("no case panics under the host's lock");
        let count = Arc::clone(counts.entry(id).or_default());
        ANSWERED.with(|answered| *answered.borrow_mut() = Some(Arc::clone(&count)));
        Some(count)
    });
    assert!(kept, "the store's first reader");
    store
}

/// Reads this ID's count from [`hosted`]. Returns `None` for other hosts or no host.
fn booked_on(store: &MemoryStore, id: WorkerId) -> Option<u32> {
    ANSWERED.with(|answered| answered.borrow_mut().take());
    store.asked_count(id)?;
    let count = ANSWERED.with(|answered| answered.borrow_mut().take())?;
    Some(count.0.load(Ordering::Relaxed))
}

/// Counts for model `m` in worker ID order, skipping rows where [`booked_on`] returns `None`.
pub(super) fn in_flight(store: &MemoryStore) -> Vec<(WorkerId, u32)> {
    let (_, mut rows) = store.all_rows();
    rows.retain(|row| row.facts.models.iter().any(|model| model == "m"));
    rows.sort_by_key(|row| row.id);
    let counted = rows
        .iter()
        .filter_map(|row| Some((row.id, booked_on(store, row.id)?)));
    counted.collect()
}

/// A pair's decode side on `target`: issued, with no alternate behind it.
fn decode_side(target: WorkerId) -> DecodeSide {
    DecodeSide {
        target,
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    }
}

/// A lease of `gateway` on `target`, issued at `now` under term 1.
pub(super) fn booking(gateway: GatewayId, id: u64, target: WorkerId, now: Instant) -> LeaseRecord {
    LeaseRecord {
        target,
        ..lease(gateway, id, 1, now)
    }
}

thread_local! {
    /// Both sides as the frame found them and what it reported, in order on this thread.
    static TOLD: RefCell<Vec<(Sides, Said)>> = const { RefCell::new(Vec::new()) };
    static TOLD_BY: RefCell<Vec<Option<DecisionSlot>>> = const { RefCell::new(Vec::new()) };
}

/// Logs, in notification order, each notification's sides and report for `told_sides` and, in
/// a log drained on its own, its decider for `told_by`.
fn heard(_: &MemoryStore, _: &StoreSnapshot, found: &Sides, said: Said, by: Option<DecisionSlot>) {
    TOLD.with(|told| told.borrow_mut().push((*found, said)));
    TOLD_BY.with(|told| told.borrow_mut().push(by));
}

fn told_by() -> Vec<Option<DecisionSlot>> {
    TOLD_BY.with(|told| std::mem::take(&mut *told.borrow_mut()))
}

/// Drains the same log as [`told_sides`], keeping just the record and report.
fn told() -> Vec<(LeaseRecord, Said)> {
    let record = |(found, said): (Sides, Said)| (found.record, said);
    told_sides().into_iter().map(record).collect()
}

fn told_sides() -> Vec<(Sides, Said)> {
    TOLD.with(|told| std::mem::take(&mut *told.borrow_mut()))
}

/// Allows five seconds for dispatch. Returns the new ID's counter and, in notification order,
/// the counters of whole leases reported abandoned to `heard` during this issue.
fn issued_at(store: &MemoryStore, target: WorkerId, at: Instant) -> (u64, Vec<u64>) {
    let counter = |id: LeaseId| id.0 & 0xffff_ffff;
    let record = LeaseRecord {
        dispatch_deadline: at + Duration::from_secs(5),
        ..booking(GatewayId(1), 0, target, at)
    };
    store.tell_through(heard);
    let before = told_sides();
    let lease = store
        .issue_decided(record, |_| ())
        .expect("minted under the store's term");
    // Keep earlier notifications and the other reports for the test.
    let abandoned = Said::Released(None, ReleaseReason::Abandoned);
    let (ended, applied): (Vec<_>, Vec<_>) = told_sides()
        .into_iter()
        .partition(|(_, said)| *said == abandoned);
    TOLD.with(|told| told.borrow_mut().extend(before.into_iter().chain(applied)));
    let ended = ended.iter().map(|(found, _)| {
        let record = found.record;
        assert_eq!(record.state, LeaseState::Released(ReleaseReason::Abandoned));
        counter(record.lease.id)
    });
    (counter(lease.id), ended.collect())
}

const GONE: Said = Said::Released(None, ReleaseReason::ClientGone);

/// A timeout signals a stalled test. Normal runs should finish well within this limit.
const PATIENCE: Duration = Duration::from_secs(20);

/// Term 1 with one ready worker. The first issue installs `heard`. Setup drains `told`.
fn handed_bed(leases: u64, now: Instant) -> (Arc<MemoryStore>, WorkerId, Vec<LeaseId>) {
    let store = Arc::new(hosted(MemoryStore::new()));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let ids = (0..leases).map(|_| LeaseId(1 << 32 | issued_at(&store, a, now).0));
    let ids = ids.collect();
    drop(told());
    (store, a, ids)
}

/// Drains [`told`] and extracts the low 32 bits of each lease ID.
fn told_ids() -> Vec<(u64, Said)> {
    let told = told().into_iter();
    told.map(|(record, said)| (record.lease.id.0 & 0xffff_ffff, said))
        .collect()
}
