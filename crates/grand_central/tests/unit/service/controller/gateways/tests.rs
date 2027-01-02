use std::{
    collections::BTreeSet,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_worker::load::state::LoadSnapshot;
use tokio::{sync::watch, task::JoinSet, time::timeout};

use super::{over_kinds, Gateways, Refused, SessionPlace, Vetoed, KINDS_MAX, VETOES_MAX};
use crate::{
    document::spec::{AppliedSpec, Assignment, PolicySpec, Recovery, RulePlaced},
    engine::{
        decision::Decision,
        sticky_sessions::{SessionRule, SessionVerdict},
        view::{Role, Session, WireModes, WorkerId},
    },
    service::{
        controller::{
            decision_slots::{tests as slot_tests, Part},
            frame_decision::{self, filing, FrameBuffers},
            lifecycle::tests::worker,
            replication::election::taken,
            wire::Checked,
        },
        elector::{ElectionSettings, Elector, TickOutcome},
    },
    store::{GatewayId, LeaseRecord, LeaseState, MemoryStore, PickRecord, WorkerStatus},
    tracking::lease::{Lease, LeaseId},
    worker_host::{tests::stand, KvTables, Members, Objects, SentTrees},
};

mod block_sizes;

impl SessionPlace {
    pub(in crate::service::controller) fn end(self, now: Instant) {
        self.gateways
            .gone(self.gateway, self.session, &self.superseded, now);
    }

    pub(crate) fn restore(&self, vetoes: &[(WorkerId, i32, Instant)], now: Instant) -> usize {
        self.gateways
            .restore((self.gateway, self.session, None), vetoes, now)
            .unwrap_or(0)
    }
}

impl Gateways {
    pub(in crate::service::controller) fn kept_trees(&self) -> Option<&Arc<SentTrees>> {
        self.trees.as_ref()
    }

    pub(in crate::service::controller) fn read_tables(&self) -> Option<&Arc<KvTables>> {
        self.sizes.as_ref()
    }

    pub(in crate::service::controller) fn ceiling(&self) -> usize {
        self.ceiling
    }

    fn noted(&self, gateway: GatewayId) -> usize {
        self.table
            .lock()
            .rows
            .get(&gateway)
            .map_or(0, |row| row.replaced.len())
    }

    fn deadlines(&self) -> usize {
        self.table.lock().deadlines.len()
    }

    fn kept(&self, gateway: GatewayId) -> usize {
        let table = self.table.lock();
        table.rows.get(&gateway).map_or(0, |row| {
            let noted: usize = row.vetoes.values().map(Vec::len).sum();
            assert_eq!(row.held, noted, "the count follows the note");
            let earliest = row.vetoes.values().flatten().map(|&(_, end)| end).min();
            assert!(
                earliest.is_none_or(|end| row.next_end.is_some_and(|next| next <= end)),
                "no end is earlier than the note says"
            );
            row.held
        })
    }
}

pub(crate) const GRACE: Duration = Duration::from_secs(10);
const A: GatewayId = GatewayId(11);
const B: GatewayId = GatewayId(12);
const C: GatewayId = GatewayId(13);
const D: GatewayId = GatewayId(14);
const MS: Duration = Duration::from_millis(1);
const TERM: u64 = 1;

pub(crate) const PATIENT: ElectionSettings = ElectionSettings {
    duration: Duration::from_secs(3600),
    renew_period: Duration::from_secs(1),
    renew_deadline: Duration::from_secs(1800),
};

pub(crate) fn leading(grace: Duration) -> (Elector, Arc<MemoryStore>, Arc<Gateways>, Instant) {
    ceiled(grace, 1_024)
}

fn ceiled(grace: Duration, ceiling: usize) -> (Elector, Arc<MemoryStore>, Arc<Gateways>, Instant) {
    let mut elector =
        Elector::alone("controller-0@10.0.0.7:30100", PATIENT).expect("the settings are in order");
    let taken = Instant::now();
    elector.lead_at(taken);
    assert_eq!(elector.fence().leader_term(taken), Some(1));
    let store = Arc::new(MemoryStore::new());
    let gateways = Arc::new(Gateways::new(
        grace,
        ceiling,
        elector.fence(),
        Arc::clone(&store),
    ));
    (elector, store, gateways, taken)
}

impl Gateways {
    pub(crate) fn welcome(
        self: &Arc<Self>,
        gateway: GatewayId,
        subject: &str,
        term: u64,
        now: Instant,
    ) -> Result<SessionPlace, Refused> {
        let seat = self.welcome_staged(gateway, subject, term, now)?;
        let mut table = self.table.lock();
        if Self::standing(&mut table, gateway, seat.session).is_some_and(|r| !r.welcomed) {
            let _ = self.store.commit_newcomer(
                (gateway, now),
                (
                    || Ok::<(), ()>(()),
                    || {
                        if let Some(row) = Self::standing(&mut table, gateway, seat.session) {
                            row.welcomed = true;
                            self.restate(&mut table, now);
                        }
                    },
                ),
            );
        }
        Ok(seat)
    }
}

fn welcomed(
    gateways: &Arc<Gateways>,
    gateway: GatewayId,
    subject: &str,
    term: u64,
    now: Instant,
) -> SessionPlace {
    gateways
        .welcome(gateway, subject, term, now)
        .expect("the table takes the Hello")
}

pub(crate) fn lease(gateway: GatewayId, id: u64, now: Instant) -> LeaseRecord {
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
        term: 0,
        issued_at: now,
        dispatch_deadline: now + Duration::from_secs(5),
        state: LeaseState::ISSUED,
    }
}

#[test]
fn a_gateway_is_present_from_its_welcome_until_its_grace_period_ends() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    assert!(gateways.presence(A, t0).is_none(), "never welcomed");

    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert!(gateways.presence(A, t0).is_some());
    assert!(gateways.presence(A, t0 + 100 * GRACE).is_some());
    assert!(gateways.presence(B, t0).is_none(), "another gateway");

    let ended = t0 + Duration::from_secs(60);
    seat.end(ended);
    assert!(gateways.presence(A, ended + GRACE - MS).is_some());
    assert!(gateways.presence(A, ended + GRACE).is_none());
}

#[test]
fn a_hello_inside_the_grace_period_changes_nothing() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);

    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0 + GRACE - MS);
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!(gateways.sweep(t0 + 100 * GRACE), 0);
    assert_eq!(store.live(A), 1, "the gap's lease stands");
    assert!(gateways.presence(A, t0 + 100 * GRACE).is_some());
    drop(seat);
}

#[test]
fn a_due_deadline_is_handed_earliest_first_and_a_later_one_stays() {
    let t0 = Instant::now();
    let at = |seconds| t0 + Duration::from_secs(seconds);
    let mut deadlines = BTreeSet::from([(at(2), B), (at(1), C), (at(3), A)]);

    assert_eq!(Gateways::pop_due(&mut deadlines, t0), None, "none is due");
    assert_eq!(deadlines.len(), 3, "the set as it stood");
    assert_eq!(Gateways::pop_due(&mut deadlines, at(2)), Some((at(1), C)));
    assert_eq!(Gateways::pop_due(&mut deadlines, at(2)), Some((at(2), B)));
    assert_eq!(
        Gateways::pop_due(&mut deadlines, at(2)),
        None,
        "a later one"
    );
    assert_eq!(Vec::from_iter(deadlines), [(at(3), A)]);
    assert_eq!(Gateways::pop_due(&mut BTreeSet::new(), at(3)), None);
}

#[test]
fn the_sweep_takes_the_due_deadlines_and_a_standing_row_has_none() {
    const ROWS: u64 = 4_096;

    let (_elector, store, gateways, t0) = ceiled(GRACE, ROWS as usize);
    let gone = welcomed(&gateways, GatewayId(1), "gateway-1", TERM, t0);
    let standing: Vec<SessionPlace> = (2..=ROWS)
        .map(|id| welcomed(&gateways, GatewayId(id), &format!("gateway-{id}"), TERM, t0))
        .collect();

    assert_eq!(gateways.deadlines(), 0, "no row has work due");
    assert_eq!(gateways.sweep(t0 + Duration::from_secs(1)), 0);

    let noted = worker(&store, "http://noted:8000");
    assert_eq!(
        standing[0].veto(noted, 1, Some(t0 + 2 * GRACE), t0),
        Vetoed::Shown
    );
    gone.end(t0);
    assert_eq!(gateways.deadlines(), 2, "the ended row and the note");
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
    assert_eq!(gateways.deadlines(), 1, "the note's is later and stays");

    assert_eq!(gateways.sweep(t0 + 2 * GRACE), 0);
    assert_eq!(gateways.kept(GatewayId(2)), 0, "the due note is pruned");
    assert_eq!(gateways.deadlines(), 0);
}

#[test]
fn the_sweep_drops_the_tickets_of_a_gateway_it_lets_go() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let gone = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let _stands = welcomed(&gateways, B, "gateway-b", TERM, t0);
    let turns = |gateway| store.with_snapshot(|world| world.front().turned_of(gateway));
    turns(A).tell(1);
    turns(B).tell(2);
    gone.end(t0);
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
    assert!(turns(A).take().is_empty(), "its list went with it");
    assert_eq!(turns(B).take(), [2], "another gateway's stands");
}

#[tokio::test]
async fn past_the_grace_period_the_sweep_lets_the_gateway_go_and_no_other() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    store.issue(lease(A, 2, t0)).expect("a lease");
    store.issue(lease(B, 1, t0)).expect("a lease");
    let gone = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let _stands = welcomed(&gateways, B, "gateway-b", TERM, t0);
    let mut of_a = gateways.presence(A, t0).expect("present");
    let mut of_b = gateways.presence(B, t0).expect("present");
    gone.end(t0);

    assert_eq!(gateways.sweep(t0 + GRACE - MS), 0);
    assert_eq!(store.live(A), 2, "inside the period nothing is let go");
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
    assert_eq!(store.live(A), 0, "the gateway's leases are released");
    assert_eq!(store.live(B), 1, "another gateway's stand");
    assert_eq!(gateways.sweep(t0 + GRACE), 0, "let go once");

    timeout(Duration::from_secs(20), of_a.ended())
        .await
        .expect("the ended presence resolves its handle");
    assert!(
        timeout(Duration::from_millis(50), of_b.ended())
            .await
            .is_err(),
        "a presence that stands resolves no handle"
    );
}

#[test]
fn a_gateway_is_not_let_go_while_a_session_it_replaced_still_runs() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    let first = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let second = welcomed(&gateways, A, "gateway-a", TERM, t0);
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert!(first.replaced() && second.replaced());
    assert_eq!(gateways.sweep(t0 + GRACE), 0, "two replaced sessions run");
    assert!(gateways.presence(A, t0 + GRACE).is_some());

    drop(second);
    assert_eq!(gateways.sweep(t0 + GRACE), 0, "a replaced session runs");
    drop(first);
    assert_eq!(gateways.sweep(t0 + GRACE), 1);

    let earlier = welcomed(&gateways, B, "gateway-b", TERM, t0);
    let later = welcomed(&gateways, B, "gateway-b", TERM, t0);
    welcomed(&gateways, B, "gateway-b", TERM, t0).end(t0);
    drop(earlier);
    assert_eq!(
        gateways.sweep(t0 + GRACE),
        0,
        "the later replaced session runs"
    );
    drop(later);
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
}

#[test]
fn a_replaced_sessions_end_and_due_sweep_cleanup_atomically() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    let replaced = welcomed(&gateways, A, "gateway-a", TERM, t0);
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert!(replaced.replaced());

    // Call `gone` as `Drop` does, then sweep while the seat still holds its `Arc`.
    gateways.gone(replaced.gateway, replaced.session, &replaced.superseded, t0);
    let let_go = gateways.sweep(t0 + GRACE);
    drop(replaced);

    assert_eq!(let_go, 1, "the next due sweep lets the gateway go");
    assert_eq!(store.live(A), 0, "the gateway's lease is released");
}

#[test]
fn a_replaced_session_that_never_ends_holds_its_gateway_one_period_more() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    let never_ends = welcomed(&gateways, A, "gateway-a", TERM, t0);
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert_eq!(gateways.sweep(t0 + 2 * GRACE - MS), 0, "one period more");
    assert!(gateways.presence(A, t0 + 2 * GRACE - MS).is_some());
    assert_eq!(gateways.sweep(t0 + 2 * GRACE), 1, "and no longer");
    assert!(gateways.presence(A, t0 + 2 * GRACE).is_none());
    drop(never_ends);
}

#[test]
fn a_row_keeps_no_note_of_a_replaced_session_that_ended() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    let mut stands = welcomed(&gateways, A, "gateway-a", TERM, t0);
    for _ in 0..8 {
        let newer = welcomed(&gateways, A, "gateway-a", TERM, t0);
        drop(stands);
        stands = newer;
    }
    assert_eq!(gateways.noted(A), 0, "no ended session remains");
    drop(stands);
}

#[tokio::test]
async fn a_hello_at_the_periods_end_meets_the_letting_go_in_one_order() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    let mut earlier = gateways.presence(A, t0).expect("present");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0 + GRACE);
    assert_eq!(store.live(A), 0, "the earlier presence's lease is released");
    timeout(Duration::from_secs(20), earlier.ended())
        .await
        .expect("the earlier presence ended");
    store.issue(lease(A, 2, t0 + GRACE)).expect("a lease");
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!(gateways.sweep(t0 + 100 * GRACE), 0);
    assert_eq!(store.live(A), 1, "the new presence keeps what it holds");
    drop(seat);

    let (_elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0 + GRACE);
    assert_eq!(store.live(A), 0);
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert!(gateways.presence(A, t0 + GRACE).is_some());
    drop(seat);
}

#[test]
fn a_closed_fence_lets_nothing_go_and_a_take_starts_every_period_again() {
    let (mut elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);

    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!(gateways.sweep(t0 + 3 * GRACE), 0);
    assert_eq!(store.live(A), 1, "a fenced replica releases nothing");

    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(gateways.sweep(retaken), 0);
    assert!(gateways.presence(A, retaken + GRACE - MS).is_some());
    assert_eq!(gateways.sweep(retaken + GRACE - MS), 0);
    assert_eq!(store.live(A), 1);
    assert_eq!(gateways.sweep(retaken + GRACE), 1);
    assert_eq!(store.live(A), 0);
}

#[test]
fn a_late_renewal_under_the_same_term_starts_every_gone_gateways_period_again() {
    let (mut elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);

    let closed = t0 + PATIENT.renew_deadline + MS;
    assert_eq!(gateways.sweep(closed), 0);
    assert_eq!(store.live(A), 1, "a fenced replica releases nothing");

    let landed = closed + GRACE;
    assert_eq!(
        elector.tick(landed).expect("the renewal"),
        TickOutcome::Renewed { term: TERM }
    );
    assert_eq!(gateways.sweep(landed), 0);
    assert!(gateways.presence(A, landed + GRACE - MS).is_some());
    assert_eq!(gateways.sweep(landed + GRACE - MS), 0);
    assert_eq!(store.live(A), 1);
    assert_eq!(gateways.sweep(landed + GRACE), 1);
    assert_eq!(store.live(A), 0);
}

#[test]
fn a_hello_right_after_a_take_keeps_what_the_gateway_held() {
    let (mut elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(t0 + GRACE), 0);

    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    let seat = welcomed(&gateways, A, "gateway-a", 2, retaken);
    assert_eq!(store.live(A), 1, "its lease stands through the gap");
    drop(seat);
}

#[tokio::test]
async fn a_second_session_supersedes_the_first_whose_end_starts_no_period() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    let first = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert!(
        timeout(Duration::from_millis(50), first.superseded())
            .await
            .is_err(),
        "a lone session is not superseded"
    );
    let second = welcomed(&gateways, A, "gateway-a", TERM, t0 + MS);
    timeout(Duration::from_secs(20), first.superseded())
        .await
        .expect("the first session is told");
    assert!(
        timeout(Duration::from_millis(50), second.superseded())
            .await
            .is_err(),
        "the newer session stands"
    );

    first.end(t0 + 2 * MS);
    assert!(gateways.presence(A, t0 + 100 * GRACE).is_some());
    assert_eq!(gateways.sweep(t0 + 100 * GRACE), 0);
    second.end(t0 + 3 * MS);
    assert!(gateways.presence(A, t0 + 3 * MS + GRACE).is_none());
}

#[test]
fn a_seats_drop_is_its_sessions_end() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    drop(welcomed(&gateways, A, "gateway-a", TERM, t0));
    let dropped = Instant::now();
    assert!(gateways.presence(A, dropped).is_some());
    assert!(gateways.presence(A, dropped + GRACE).is_none());
}

#[test]
fn a_seat_tells_the_grace_period_of_its_own_table() {
    for grace in [Duration::from_millis(60), Duration::from_secs(3_600)] {
        let (_elector, _store, gateways, t0) = leading(grace);
        let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
        assert_eq!(seat.grace(), grace);
    }
}

#[test]
fn a_replaced_sessions_late_end_is_no_end_of_a_later_presences_session() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    let first = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let second = welcomed(&gateways, A, "gateway-a", TERM, t0 + MS);
    second.end(t0 + 2 * MS);
    assert_eq!(gateways.sweep(t0 + 2 * MS + 2 * GRACE), 1);

    let third = welcomed(&gateways, A, "gateway-a", TERM, t0 + 2 * GRACE + 3 * MS);
    first.end(t0 + 2 * GRACE + 4 * MS);
    let later = t0 + 5 * GRACE;
    assert!(gateways.presence(A, later).is_some(), "its session stands");
    assert_eq!(gateways.sweep(later), 0);
    drop(third);
}

#[test]
fn the_session_counter_never_wraps_or_reuses_zero() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    gateways.table.lock().sessions = u64::MAX - 1;
    let stands = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(stands.session, u64::MAX);

    let attempted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gateways.welcome(A, "gateway-a", TERM, t0)
    }));
    assert!(attempted.is_ok(), "counter exhaustion must not panic");
    assert!(
        matches!(attempted.expect("checked above"), Err(Refused::Exhausted)),
        "an exhausted counter refuses the Hello"
    );
    assert!(!stands.replaced(), "the standing session is not superseded");
    let table = gateways.table.lock();
    let row = table.rows.get(&A).expect("the standing row");
    assert_eq!(table.sessions, u64::MAX);
    assert_eq!(row.session, u64::MAX);
    assert!(row.gone.is_none(), "the row's session still stands");
}

#[test]
fn a_hello_whose_fence_closed_since_the_sessions_read_takes_no_seat_and_lets_nothing_go() {
    let (mut elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);

    assert!(elector.release().expect("the release"));
    assert_eq!(
        gateways.welcome(A, "gateway-a", TERM, t0 + GRACE).err(),
        Some(Refused::Stepped {
            read: TERM,
            shown: None
        })
    );
    assert_eq!(store.live(A), 1, "a fenced replica releases nothing");
}

#[tokio::test]
async fn a_hello_read_under_an_earlier_term_supersedes_no_session_of_the_later_one() {
    let (mut elector, _store, gateways, t0) = leading(GRACE);
    assert!(elector.release().expect("the release"));
    let again = t0 + MS;
    assert_eq!(
        elector.tick(again).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    let stands = welcomed(&gateways, A, "gateway-a", 2, again);

    assert_eq!(
        gateways.welcome(A, "gateway-a", TERM, again).err(),
        Some(Refused::Stepped {
            read: TERM,
            shown: Some(2)
        })
    );
    assert!(
        timeout(Duration::from_millis(50), stands.superseded())
            .await
            .is_err(),
        "the standing session keeps its seat"
    );
    assert!(gateways.presence(A, again).is_some());
    drop(stands);
}

#[test]
fn a_hello_past_the_ceiling_is_refused_and_a_present_gateways_is_taken() {
    let (_elector, _store, gateways, t0) = ceiled(GRACE, 3);
    let first = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let second = welcomed(&gateways, B, "gateway-b", TERM, t0);
    let third = welcomed(&gateways, C, "gateway-c", TERM, t0);
    assert_eq!(
        gateways.welcome(D, "gateway-d", TERM, t0).err(),
        Some(Refused::Full { ceiling: 3 })
    );
    assert!(gateways.presence(D, t0).is_none());
    let again = welcomed(&gateways, A, "gateway-a", TERM, t0);

    third.end(t0);
    assert_eq!(
        gateways
            .welcome(D, "gateway-d", TERM, t0 + GRACE - MS)
            .err(),
        Some(Refused::Full { ceiling: 3 })
    );
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
    let fourth = welcomed(&gateways, D, "gateway-d", TERM, t0 + GRACE);
    drop((first, second, again, fourth));
}

#[tokio::test]
async fn a_hello_of_another_subject_under_a_present_gateways_key_is_refused() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    store.issue(lease(A, 1, t0)).expect("a lease");
    let stands = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(
        gateways.welcome(A, "gateway-b", TERM, t0).err(),
        Some(Refused::AnotherSubject)
    );
    assert!(
        timeout(Duration::from_millis(50), stands.superseded())
            .await
            .is_err(),
        "the present gateway's session stands"
    );
    assert_eq!(store.live(A), 1);

    stands.end(t0);
    assert_eq!(
        gateways
            .welcome(A, "gateway-b", TERM, t0 + GRACE - MS)
            .err(),
        Some(Refused::AnotherSubject)
    );
    let other = welcomed(&gateways, A, "gateway-b", TERM, t0 + GRACE);
    assert_eq!(store.live(A), 0, "the first gateway's lease went with it");
    drop(other);
}

#[tokio::test]
async fn the_sweeps_task_lets_a_gone_gateway_go_and_ends_at_its_stop() {
    let grace = Duration::from_millis(60);
    let (_elector, store, gateways, t0) = leading(grace);
    store.issue(lease(A, 1, t0)).expect("a lease");
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let sweeper = Arc::clone(&gateways);
    task.spawn(async move { sweeper.run(stopped).await });

    let ended = Instant::now();
    drop(welcomed(&gateways, A, "gateway-a", TERM, ended));
    let started = Instant::now();
    while store.live(A) > 0 {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the sweep let nothing go in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(
        ended.elapsed() >= grace,
        "let go {:?} after the end, inside the period of {grace:?}",
        ended.elapsed()
    );

    stop.send_replace(true);
    timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
}

#[tokio::test]
async fn the_sweeps_task_ends_a_lease_past_its_dispatch_deadline() {
    let (_elector, store, gateways, t0) = leading(Duration::from_millis(60));
    let due = LeaseRecord {
        dispatch_deadline: t0,
        ..lease(A, 1, t0)
    };
    store.issue(due).expect("a lease");
    store.issue(lease(A, 2, t0)).expect("a lease");
    let _stands = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let sweeper = Arc::clone(&gateways);
    task.spawn(async move { sweeper.run(stopped).await });

    let started = Instant::now();
    while store.live(A) > 1 {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "the sweep ended no due lease in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(MemoryStore::get(&store, A, LeaseId(1)).is_none());
    assert!(MemoryStore::get(&store, A, LeaseId(2)).is_some());

    stop.send_replace(true);
    timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
}

#[tokio::test]
async fn the_sweeps_task_ends_the_absence_of_a_key_that_stays_away() {
    let (_elector, store, gateways, _t0) = leading(Duration::from_millis(60));
    let mut document = PolicySpec::preset("manual").expect("a preset of this build");
    document.generation = 1;
    let rule = document.rule_mut(0);
    let rule = rule.expect("the preset's rule");
    (rule.ttl_s, rule.sweep_s) = (1, 1);
    let spec = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(spec).expect("a first generation");
    let w = worker(&store, "http://a:8000");
    let key = Session::from_raw(7);
    let held = || {
        let world = store.snapshot();
        let table = world.spec().engine().sessions();
        table.pins(key).map(|pins| pins[0])
    };
    let left = Instant::now();
    let revision = store.row(w).expect("the row").revision;
    store.remove(w, revision).expect("removed");
    let never = SessionRule {
        assignment: Assignment::default(),
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::default(),
        rule_placed: RulePlaced::default(),
        sides: Default::default(),
    };
    let world = store.snapshot();
    let table = world.spec().engine().sessions();
    table.lookup(key, store.micros(left), &never);
    table.dispatched(key, SessionVerdict::Pinned, w, 0);
    assert_eq!(held(), Some(w), "inside its time");
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let sweeper = Arc::clone(&gateways);
    task.spawn(async move { sweeper.run(stopped).await });
    while held().is_some() {
        assert!(
            left.elapsed() < Duration::from_secs(20),
            "the task ended no absence in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(
        left.elapsed() >= Duration::from_secs(1),
        "the pin left inside the absence's time"
    );
    stop.send_replace(true);
    timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
}

#[tokio::test]
async fn the_sweeps_task_runs_the_pass_of_the_replicas_trees() {
    let (elector, store, _gateways, _t0) = leading(Duration::from_millis(60));
    let trees = Arc::new(SentTrees::default());
    let gateways = Gateways::new(
        Duration::from_millis(60),
        1_024,
        elector.fence(),
        Arc::clone(&store),
    );
    let gateways = Arc::new(gateways.keeping(Some(Arc::clone(&trees))));
    let tree = trees.token_tree("m");
    let (left, stays) = ("http://a:8000", "http://b:8000");
    tree.insert_tokens(&[1, 2, 3, 4], left);
    tree.insert_tokens(&[1, 2, 5, 6], stays);
    trees.left(left);
    assert_eq!(tree.tenant_token_size(&left.into()), 4, "no tick yet");
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    task.spawn(async move { gateways.run(stopped).await });
    let since = Instant::now();
    while tree.tenant_token_size(&left.into()) != 0 {
        assert!(
            since.elapsed() < Duration::from_secs(20),
            "the task ran no pass in 20 s"
        );
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert_eq!(tree.tenant_token_size(&stays.into()), 4);
    stop.send_replace(true);
    timeout(Duration::from_secs(20), task.join_next())
        .await
        .expect("the task ends within 20 s of its stop")
        .expect("one task")
        .expect("it ended by itself");
}

const BREAKER: i32 = 1;
const LIVENESS: i32 = 2;
const S: Duration = Duration::from_secs(1);

#[test]
fn the_store_shows_the_latest_end_of_a_workers_kinds_and_a_clear_lifts_its_kind_alone() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, LIVENESS, Some(t0 + 9 * S), t0), Vetoed::Shown);
    assert!(store.vetoed(A, w, t0 + 9 * S - MS));
    assert!(!store.vetoed(A, w, t0 + 9 * S));
    assert!(!store.vetoed(B, w, t0));

    assert_eq!(seat.veto(w, LIVENESS, None, t0 + S), Vetoed::Shown);
    assert!(store.vetoed(A, w, t0 + 5 * S - MS));
    assert!(!store.vetoed(A, w, t0 + 5 * S));
    assert_eq!(
        seat.veto(w, BREAKER, Some(t0 + 3 * S), t0 + S),
        Vetoed::Shown
    );
    assert!(!store.vetoed(A, w, t0 + 3 * S));
    assert_eq!(seat.veto(w, BREAKER, None, t0 + 2 * S), Vetoed::Shown);
    assert!(!store.vetoed(A, w, t0 + 2 * S));
    assert_eq!(gateways.kept(A), 0);
}

#[test]
fn an_end_at_the_frames_instant_lifts_its_kind_as_a_clear_does() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + S), t0 + S), Vetoed::Shown);
    assert!(!store.vetoed(A, w, t0 + S));
    assert_eq!(gateways.kept(A), 0);
}

#[test]
fn a_kind_this_build_has_no_name_for_stands_and_clears_like_the_others() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(seat.veto(w, 7, Some(t0 + 9 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, BREAKER, None, t0), Vetoed::Shown);
    assert!(
        store.vetoed(A, w, t0 + 9 * S - MS),
        "the unnamed kind stands"
    );
    assert_eq!(seat.veto(w, 7, None, t0), Vetoed::Shown);
    assert!(!store.vetoed(A, w, t0));
}

fn bits(store: &MemoryStore, gateway: GatewayId, worker: WorkerId, now: Instant) -> (bool, bool) {
    let world = store.snapshot();
    let vetoes = world.gateway_vetoes(gateway);
    let veto = vetoes.standing_among(&[(worker, 0)], now).next();
    veto.map_or((false, false), |veto| (veto.held, true))
}

#[test]
fn the_store_is_shown_the_hold_among_a_workers_kinds() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let (held, doubted, clear) = ((true, true), (false, true), (false, false));
    assert_eq!(seat.veto(w, LIVENESS, Some(t0 + 9 * S), t0), Vetoed::Shown);
    assert_eq!(bits(&store, A, w, t0), doubted);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert_eq!(bits(&store, A, w, t0 + 5 * S - MS), held);
    assert_eq!(bits(&store, A, w, t0 + 5 * S), doubted);
    assert_eq!(bits(&store, A, w, t0 + 9 * S), clear);
    assert_eq!(bits(&store, B, w, t0), clear);
    assert_eq!(seat.veto(w, LIVENESS, None, t0), Vetoed::Shown);
    assert_eq!(bits(&store, A, w, t0), held);
    assert_eq!(bits(&store, A, w, t0 + 5 * S), clear);
    assert_eq!(seat.veto(w, LIVENESS, Some(t0 + 9 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, BREAKER, None, t0), Vetoed::Shown);
    assert_eq!(bits(&store, A, w, t0), doubted);
    assert_eq!(seat.veto(w, 7, Some(t0 + 3 * S), t0), Vetoed::Shown);
    assert_eq!(bits(&store, A, w, t0), held);
    assert_eq!(bits(&store, A, w, t0 + 3 * S), doubted);
}

#[test]
fn a_hellos_list_is_shown_with_the_hold_among_each_workers_kinds() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let (held, doubted) = (
        worker(&store, "http://a:8000"),
        worker(&store, "http://b:8000"),
    );
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let list = [
        (held, BREAKER, t0 + 5 * S),
        (held, LIVENESS, t0 + 9 * S),
        (doubted, LIVENESS, t0 + 9 * S),
    ];
    assert_eq!(seat.restore(&list, t0), 3);
    assert_eq!(bits(&store, A, held, t0), (true, true));
    assert_eq!(bits(&store, A, held, t0 + 5 * S), (false, true));
    assert_eq!(bits(&store, A, doubted, t0), (false, true));
    assert_eq!(bits(&store, A, doubted, t0 + 9 * S), (false, false));
}

#[test]
fn a_veto_on_a_worker_with_no_row_is_dropped_and_nothing_of_it_is_kept() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let unheld = WorkerId(77);
    assert_eq!(
        seat.veto(unheld, BREAKER, Some(t0 + 5 * S), t0),
        Vetoed::NoWorker
    );
    assert!(!store.vetoed(A, unheld, t0));
    assert_eq!(gateways.kept(A), 0);
    assert_eq!(seat.veto(unheld, BREAKER, None, t0), Vetoed::Shown);
    let list = [(unheld, BREAKER, t0 + 5 * S)];
    assert_eq!(seat.restore(&list, t0), 0);
    assert!(!store.vetoed(A, unheld, t0));
    assert_eq!(gateways.kept(A), 0);
}

#[test]
fn a_worker_registered_again_starts_clean_and_an_end_past_its_instant_is_not_kept() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 60 * S), t0), Vetoed::Shown);
    let revision = store.row(w).expect("the row").revision;
    store.remove(w, revision).expect("removed");
    assert_eq!(worker(&store, "http://a:8000"), w, "the same id");
    assert!(!store.vetoed(A, w, t0), "the veto left with the row");

    assert_eq!(
        seat.veto(w, LIVENESS, Some(t0 + 5 * S), t0 + S),
        Vetoed::Shown
    );
    assert!(store.vetoed(A, w, t0 + 5 * S - MS));
    assert!(!store.vetoed(A, w, t0 + 5 * S));
    assert_eq!(gateways.kept(A), 1);

    for n in 0..40 {
        let w = worker(&store, &format!("http://w{n}:8000"));
        assert_eq!(
            seat.veto(w, BREAKER, Some(t0 + 5 * S), t0 + S),
            Vetoed::Shown
        );
    }
    assert_eq!(gateways.kept(A), 41);
    assert_eq!(gateways.sweep(t0 + 5 * S), 0);
    assert_eq!(gateways.kept(A), 0);
}

#[test]
fn the_letting_go_lifts_every_veto_of_the_gateway_and_no_other_gateways() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let gone = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let stands = welcomed(&gateways, B, "gateway-b", TERM, t0);
    let until = t0 + 100 * GRACE;
    assert_eq!(gone.veto(w, BREAKER, Some(until), t0), Vetoed::Shown);
    assert_eq!(stands.veto(w, BREAKER, Some(until), t0), Vetoed::Shown);
    gone.end(t0);

    assert_eq!(gateways.sweep(t0 + GRACE - MS), 0);
    assert!(store.vetoed(A, w, t0 + GRACE - MS));
    assert_eq!(gateways.sweep(t0 + GRACE), 1);
    assert!(!store.vetoed(A, w, t0 + GRACE));
    assert!(store.vetoed(B, w, t0 + GRACE), "another gateway's stands");
    drop(stands);
}

#[test]
fn a_pass_lets_its_gateways_go_in_one_publication_of_the_store() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let until = t0 + 100 * GRACE;
    let stands = welcomed(&gateways, C, "gateway-c", TERM, t0);
    assert_eq!(stands.veto(w, BREAKER, Some(until), t0), Vetoed::Shown);
    for (gateway, subject) in [(A, "gateway-a"), (B, "gateway-b")] {
        let gone = welcomed(&gateways, gateway, subject, TERM, t0);
        assert_eq!(gone.veto(w, BREAKER, Some(until), t0), Vetoed::Shown);
        gone.end(t0);
    }

    let published = store.publications();
    assert_eq!(gateways.sweep(t0 + GRACE - MS), 0);
    assert_eq!(store.publications(), published);
    assert_eq!(gateways.sweep(t0 + GRACE), 2);
    assert_eq!(
        store.publications(),
        published + 1,
        "one world for the pass"
    );
    assert!(!store.vetoed(A, w, t0 + GRACE) && !store.vetoed(B, w, t0 + GRACE));
    assert!(store.vetoed(C, w, t0 + GRACE), "a present gateway's stands");
    drop(stands);
}

#[test]
fn a_replaced_sessions_veto_writes_nothing() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let first = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let second = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(
        first.veto(w, BREAKER, Some(t0 + 5 * S), t0),
        Vetoed::Replaced
    );
    assert!(!store.vetoed(A, w, t0));
    assert_eq!(second.veto(w, BREAKER, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert_eq!(first.veto(w, BREAKER, None, t0), Vetoed::Replaced);
    assert_eq!(first.restore(&[], t0), 0);
    assert!(store.vetoed(A, w, t0));
    drop((first, second));
}

#[test]
fn a_hellos_list_is_the_gateways_vetoes_whole_and_the_later_end_of_a_pair_stands() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let listed = worker(&store, "http://a:8000");
    let omitted = worker(&store, "http://b:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(
        seat.veto(listed, BREAKER, Some(t0 + 60 * S), t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat.veto(omitted, BREAKER, Some(t0 + 60 * S), t0),
        Vetoed::Shown
    );
    seat.end(t0);

    let now = t0 + S;
    let seat = welcomed(&gateways, A, "gateway-a", TERM, now);
    for pair in [[6, 7], [7, 6]] {
        let list = [
            (listed, BREAKER, now + 3 * S),
            (listed, LIVENESS, now + pair[0] * S),
            (listed, LIVENESS, now + pair[1] * S),
            (WorkerId(77), BREAKER, now + 9 * S),
            (omitted, LIVENESS, now),
        ];
        assert_eq!(seat.restore(&list, now), 2, "two ends of one worker");
        assert!(store.vetoed(A, listed, now + 7 * S - MS));
        assert!(!store.vetoed(A, listed, now + 7 * S), "the later end");
        assert!(!store.vetoed(A, omitted, now), "what the list omits");
        assert_eq!(gateways.kept(A), 2);
    }
    assert_eq!(seat.restore(&[], now), 0);
    assert!(!store.vetoed(A, listed, now));
    assert_eq!(gateways.kept(A), 0);
    drop(seat);
}

#[test]
fn a_worker_holds_its_ceiling_of_kinds_and_one_more_writes_nothing() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    for kind in 1..=kinds {
        assert_eq!(seat.veto(w, kind, Some(t0 + 5 * S), t0), Vetoed::Shown);
    }
    assert_eq!(gateways.kept(A), KINDS_MAX);

    assert_eq!(seat.veto(w, kinds + 1, Some(t0 + 9 * S), t0), Vetoed::Full);
    assert_eq!(gateways.kept(A), KINDS_MAX);
    assert!(store.vetoed(A, w, t0 + 5 * S - MS));
    assert!(
        !store.vetoed(A, w, t0 + 5 * S),
        "the refused end is not shown"
    );

    assert_eq!(seat.veto(w, 1, Some(t0 + 6 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, kinds + 1, None, t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, 2, None, t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, kinds + 1, Some(t0 + 9 * S), t0), Vetoed::Shown);
    assert!(store.vetoed(A, w, t0 + 9 * S - MS));
    assert_eq!(gateways.kept(A), KINDS_MAX);
    drop(seat);
}

#[test]
fn a_workers_ceiling_of_kinds_leaves_with_its_row() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    for kind in 1..=kinds {
        assert_eq!(seat.veto(w, kind, Some(t0 + 60 * S), t0), Vetoed::Shown);
    }
    assert_eq!(seat.veto(w, kinds + 1, Some(t0 + 60 * S), t0), Vetoed::Full);
    let revision = store.row(w).expect("the row").revision;
    store.remove(w, revision).expect("removed");
    assert_eq!(worker(&store, "http://a:8000"), w, "the same id");
    assert_eq!(seat.veto(w, kinds + 1, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert!(
        !store.vetoed(A, w, t0 + 5 * S),
        "no end of the row before it"
    );
    assert_eq!(gateways.kept(A), 1);
    drop(seat);
}

#[test]
fn a_gateway_holds_its_ceiling_of_vetoes_and_one_more_writes_nothing() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    let workers: Vec<WorkerId> = (0..VETOES_MAX / KINDS_MAX)
        .map(|n| worker(&store, &format!("http://w{n}:8000")))
        .collect();
    let list: Vec<(WorkerId, i32, Instant)> = workers
        .iter()
        .enumerate()
        .flat_map(|(n, &w)| {
            let end = t0 + if n == 0 { 5 * S } else { 60 * S };
            (1..=kinds).map(move |kind| (w, kind, end))
        })
        .collect();
    assert_eq!(seat.restore(&list, t0), VETOES_MAX);
    assert_eq!(gateways.kept(A), VETOES_MAX);

    let one_more = worker(&store, "http://one-more:8000");
    assert_eq!(
        seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S),
        Vetoed::Over
    );
    assert!(!store.vetoed(A, one_more, t0 + S));
    assert_eq!(gateways.kept(A), VETOES_MAX);
    assert_eq!(
        seat.veto(workers[1], 1, Some(t0 + 61 * S), t0 + S),
        Vetoed::Shown
    );
    assert_eq!(seat.veto(one_more, BREAKER, None, t0 + S), Vetoed::Shown);
    assert_eq!(gateways.kept(A), VETOES_MAX);

    assert_eq!(
        seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + 5 * S),
        Vetoed::Shown
    );
    assert!(store.vetoed(A, one_more, t0 + 5 * S));
    assert_eq!(gateways.kept(A), VETOES_MAX - KINDS_MAX + 1);
    drop(seat);
}

fn full_list(workers: &[WorkerId], t0: Instant) -> Vec<(WorkerId, i32, Instant)> {
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    workers
        .iter()
        .flat_map(|&w| (1..=kinds).map(move |kind| (w, kind, t0 + 60 * S)))
        .collect()
}

fn filled(store: &MemoryStore, seat: &SessionPlace, t0: Instant) -> Vec<WorkerId> {
    let workers: Vec<WorkerId> = (0..VETOES_MAX / KINDS_MAX)
        .map(|n| worker(store, &format!("http://w{n}:8000")))
        .collect();
    assert_eq!(seat.restore(&full_list(&workers, t0), t0), VETOES_MAX);
    workers
}

#[test]
fn a_gateways_ceiling_counts_no_end_of_a_row_that_left() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let workers = filled(&store, &seat, t0);
    for &w in &workers[1..] {
        let revision = store.row(w).expect("the row").revision;
        store.remove(w, revision).expect("removed");
    }
    assert_eq!(gateways.kept(A), VETOES_MAX);

    let one_more = worker(&store, "http://one-more:8000");
    assert_eq!(
        seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S),
        Vetoed::Shown
    );
    assert!(store.vetoed(A, one_more, t0 + S));
    assert_eq!(gateways.kept(A), KINDS_MAX + 1);
    drop(seat);
}

#[test]
fn a_refusal_at_a_true_ceiling_asks_the_store_once_a_membership_epoch() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let workers = filled(&store, &seat, t0);
    let one_more = worker(&store, "http://one-more:8000");
    assert_eq!(
        seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S),
        Vetoed::Over
    );
    // Worker rows leave only through membership writes. Clear the veto directly to keep the epoch.
    MemoryStore::gateway_veto(&store, A, workers[1], None);
    assert!(!store.vetoed(A, workers[1], t0 + S));
    assert_eq!(
        seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S),
        Vetoed::Over,
        "the store was asked twice under one membership epoch"
    );
    let _late = worker(&store, "http://late:8000");
    assert_eq!(
        seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S),
        Vetoed::Shown
    );
    assert!(store.vetoed(A, one_more, t0 + S));
    assert_eq!(gateways.kept(A), VETOES_MAX - KINDS_MAX + 1);
    drop(seat);
}

#[test]
fn a_noted_worker_removed_under_a_kept_epoch_has_the_store_asked_again() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let workers = filled(&store, &seat, t0);
    let one_more = worker(&store, "http://one-more:8000");
    let frame = || seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S);
    assert_eq!((frame(), frame()), (Vetoed::Over, Vetoed::Over));
    let revision = store.row(workers[1]).expect("the row").revision;
    store.remove(workers[1], revision).expect("removed");
    assert_eq!(frame(), Vetoed::Shown);
    assert!(store.vetoed(A, one_more, t0 + S));
    assert_eq!(gateways.kept(A), VETOES_MAX - KINDS_MAX + 1);
    drop(seat);
}

#[test]
fn a_list_that_replaces_the_note_drops_the_epoch_its_walk_kept() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let workers = filled(&store, &seat, t0);
    let one_more = worker(&store, "http://one-more:8000");
    let frame = || seat.veto(one_more, BREAKER, Some(t0 + 60 * S), t0 + S);
    assert_eq!(frame(), Vetoed::Over);
    assert_eq!(seat.restore(&full_list(&workers, t0), t0), VETOES_MAX);
    MemoryStore::gateway_veto(&store, A, workers[1], None);
    assert_eq!(frame(), Vetoed::Shown);
    assert_eq!(gateways.kept(A), VETOES_MAX - KINDS_MAX + 1);
    drop(seat);
}

#[test]
fn an_end_a_frame_sets_nearest_frees_its_place_at_the_ceiling_once_past() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let workers = filled(&store, &seat, t0);
    assert_eq!(
        seat.veto(workers[0], 1, Some(t0 + 5 * S), t0),
        Vetoed::Shown
    );
    assert_eq!(
        seat.veto(workers[1], 1, Some(t0 + 7 * S), t0),
        Vetoed::Shown
    );
    assert_eq!(gateways.kept(A), VETOES_MAX);
    let first = worker(&store, "http://one-more:8000");
    let second = worker(&store, "http://two-more:8000");
    let frame = |w, at| seat.veto(w, BREAKER, Some(t0 + 60 * S), t0 + at);
    assert_eq!(frame(first, S), Vetoed::Over);
    assert_eq!(frame(first, 5 * S), Vetoed::Shown);
    assert_eq!(frame(second, 6 * S), Vetoed::Over);
    assert_eq!(frame(second, 7 * S), Vetoed::Shown);
    assert_eq!(gateways.kept(A), VETOES_MAX);
    drop(seat);
}

#[test]
fn a_kinds_earlier_end_under_a_later_one_leaves_the_later_end_shown() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 60 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, LIVENESS, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert!(store.vetoed(A, w, t0 + 30 * S));
    assert!(!store.vetoed(A, w, t0 + 60 * S));
    drop(seat);
}

#[test]
fn a_third_kinds_frame_leaves_the_latest_of_the_other_ends_shown() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let third = BREAKER.max(LIVENESS) + 1;
    assert_eq!(seat.veto(w, BREAKER, Some(t0 + 60 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, LIVENESS, Some(t0 + 5 * S), t0), Vetoed::Shown);
    assert_eq!(seat.veto(w, third, Some(t0 + S), t0), Vetoed::Shown);
    assert!(store.vetoed(A, w, t0 + 30 * S));
    assert!(!store.vetoed(A, w, t0 + 60 * S));
    drop(seat);
}

#[test]
fn an_end_past_its_instant_frees_its_place_at_a_frame() {
    let (_elector, store, gateways, t0) = leading(GRACE);
    let w = worker(&store, "http://a:8000");
    let seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    assert_eq!(seat.veto(w, 1, Some(t0 + S), t0), Vetoed::Shown);
    for kind in 2..=kinds {
        assert_eq!(seat.veto(w, kind, Some(t0 + 60 * S), t0), Vetoed::Shown);
    }
    assert_eq!(seat.veto(w, kinds + 1, Some(t0 + 60 * S), t0), Vetoed::Full);
    assert_eq!(
        seat.veto(w, kinds + 1, Some(t0 + 60 * S), t0 + S),
        Vetoed::Shown,
        "an end past its instant held its place"
    );
    assert_eq!(gateways.kept(A), KINDS_MAX);
    drop(seat);
}

#[test]
fn a_list_holds_a_workers_ceiling_of_kinds_and_no_more() {
    let kinds = i32::try_from(KINDS_MAX).expect("a small number");
    let w = WorkerId(1);
    let list = |last: i32| (1..=last).map(move |kind| (w, kind));
    assert!(!over_kinds(list(kinds)));
    assert!(over_kinds(list(kinds + 1)));
    assert!(!over_kinds(list(kinds).chain(list(kinds))));
    let other = (1..=kinds).map(|kind| (WorkerId(2), kind));
    assert!(!over_kinds(list(kinds).chain(other)));
}

#[test]
fn a_snapshot_right_after_a_take_tells_a_gone_gateway_from_the_take() {
    let (mut elector, _store, gateways, t0) = leading(GRACE);
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(t0 + GRACE), 0);

    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    let told = |now: Instant| {
        let seen = gateways.seen(now);
        seen.iter()
            .map(|row| (row.gateway, row.gone))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        told(retaken),
        [(A, Some(retaken))],
        "the period starts at the read"
    );
    assert_eq!(
        told(retaken + S),
        [(A, Some(retaken))],
        "a second read moves nothing"
    );
    assert_eq!(gateways.sweep(retaken + GRACE - MS), 0);
    assert_eq!(gateways.sweep(retaken + GRACE), 1);
    assert!(gateways.seen(retaken + GRACE).is_empty());
}

#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn the_hold_of_the_tables_lock_by_a_snapshot_measured() {
    use std::io::Write as _;

    const PASSES: usize = 25;
    let mut out = std::io::stdout();
    // Walking the ballast before each cold read simulates an idle table falling out of cache.
    let ballast = vec![1_u8; 256 << 20];
    for (label, name, zone) in [("usual", 32, 16), ("longest", 253, 256)] {
        for held in [64_u64, 1_024, 4_096] {
            let (_elector, _store, gateways, t0) = ceiled(GRACE, 4_096);
            let zone = "z".repeat(zone);
            let seats: Vec<_> = (0..held)
                .map(|n| {
                    let seat =
                        gateways.welcome(GatewayId(n + 1), &format!("{n:0>name$}"), TERM, t0);
                    let seat = seat.expect("under the table's ceiling");
                    seat.said(3, &zone);
                    seat
                })
                .collect();
            for walked in [false, true] {
                let mut holds: Vec<Duration> = (0..PASSES)
                    .map(|_| {
                        if walked {
                            let lines = ballast.iter().step_by(64);
                            let sum: u64 = lines.map(|byte| u64::from(*byte)).sum();
                            std::hint::black_box(sum);
                        }
                        let since = Instant::now();
                        let seen = gateways.seen(t0);
                        let hold = since.elapsed();
                        assert_eq!(seen.len(), seats.len());
                        hold
                    })
                    .collect();
                holds.sort_unstable();
                let (median, longest) = (holds[PASSES / 2], holds[PASSES - 1]);
                let caches = if walked { "out of" } else { "in" };
                writeln!(
                    out,
                    "{held} gateways, {label} names, {caches} the caches: median {} us, longest {} us",
                    median.as_micros(),
                    longest.as_micros()
                )
                .expect("stdout");
            }
        }
    }
    for (label, name, zone) in [("usual", 32, 16), ("longest", 253, 256)] {
        let (mut elector, _store, gateways, t0) = ceiled(GRACE, 4_096);
        let zone = "z".repeat(zone);
        for n in 0..4_096_u64 {
            let seat = gateways.welcome(GatewayId(n + 1), &format!("{n:0>name$}"), TERM, t0);
            let seat = seat.expect("under the table's ceiling");
            seat.said(3, &zone);
            seat.end(t0);
        }
        let mut takes = 0_u32;
        for walked in [false, true] {
            let mut holds: Vec<Duration> = (0..PASSES)
                .map(|_| {
                    takes += 1;
                    let now = t0 + takes * 3 * GRACE;
                    assert!(elector.release().expect("the release"));
                    let taken = elector.tick(now).expect("the take");
                    assert!(matches!(taken, TickOutcome::Acquired { .. }), "{taken:?}");
                    if walked {
                        let lines = ballast.iter().step_by(64);
                        let sum: u64 = lines.map(|byte| u64::from(*byte)).sum();
                        std::hint::black_box(sum);
                    }
                    let since = Instant::now();
                    let seen = gateways.seen(now);
                    let hold = since.elapsed();
                    assert_eq!(seen.len(), 4_096);
                    hold
                })
                .collect();
            holds.sort_unstable();
            let (median, longest) = (holds[PASSES / 2], holds[PASSES - 1]);
            let caches = if walked { "out of" } else { "in" };
            writeln!(
                out,
                "4096 gateways gone, {label} names, the first read behind a take, {caches} the caches: median {} us, longest {} us",
                median.as_micros(),
                longest.as_micros()
            )
            .expect("stdout");
        }
    }
}

fn told(counts: &mut watch::Receiver<u64>) -> bool {
    let told = counts.has_changed().expect("the table stands");
    counts.mark_unchanged();
    told
}

fn hosts_shown(store: &MemoryStore) -> u64 {
    let mut page = String::new();
    store.with_snapshot(|world| world.applied().render_series(&mut page));
    let shown = page
        .lines()
        .find_map(|line| line.strip_prefix("smg_policy_hosts "));
    shown.map_or(0, |count| count.parse().expect("a count"))
}

#[test]
fn the_table_states_its_count_from_one_grace_period_behind_a_take() {
    let (_elector, _store, gateways, t0) = leading(GRACE);
    let mut counts = gateways.counts();
    assert_eq!(gateways.stated(), 0, "no read of the fence yet");

    let gone = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let _b = welcomed(&gateways, B, "gateway-b", TERM, t0 + MS);
    assert_eq!(gateways.sweep(t0 + GRACE - MS), 0);
    assert_eq!((gateways.stated(), told(&mut counts)), (0, false));

    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!((gateways.stated(), told(&mut counts)), (2, true));

    let later = t0 + GRACE + MS;
    let _c = welcomed(&gateways, C, "gateway-c", TERM, later);
    assert_eq!((gateways.stated(), told(&mut counts)), (3, false));
    assert_eq!(gateways.sweep(later), 0);
    assert_eq!((gateways.stated(), told(&mut counts)), (3, true));
    assert_eq!(gateways.sweep(later + MS), 0);
    assert_eq!(
        (gateways.stated(), told(&mut counts)),
        (3, false),
        "the count as it stood"
    );

    gone.end(later);
    assert_eq!(gateways.sweep(later + GRACE - MS), 0);
    assert_eq!((gateways.stated(), told(&mut counts)), (3, false));
    assert_eq!(gateways.sweep(later + GRACE), 1);
    assert_eq!((gateways.stated(), told(&mut counts)), (2, true));
    let _a = welcomed(&gateways, A, "gateway-a", TERM, later + GRACE);
    assert_eq!(gateways.stated(), 3);
}

#[test]
fn a_closed_fence_states_no_count_and_a_take_states_none_for_one_period() {
    let (mut elector, _store, gateways, t0) = leading(GRACE);
    let _a = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let _b = welcomed(&gateways, B, "gateway-b", TERM, t0);
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!(gateways.stated(), 2);

    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(t0 + GRACE + MS), 0);
    assert_eq!(gateways.stated(), 0, "nobody leads here");

    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(gateways.sweep(retaken), 0);
    assert_eq!(gateways.sweep(retaken + GRACE - MS), 0);
    assert_eq!(gateways.stated(), 0, "inside the period behind the take");
    assert_eq!(gateways.sweep(retaken + GRACE), 0);
    assert_eq!(gateways.stated(), 2, "the sessions that stand");
}

#[test]
fn a_take_that_a_presence_reads_first_states_no_count_from_that_read() {
    let (mut elector, _store, gateways, t0) = leading(GRACE);
    let _a = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!(gateways.stated(), 1);

    assert!(elector.release().expect("the release"));
    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert_eq!(gateways.stated(), 1, "no read behind the take yet");
    assert!(gateways.presence(A, retaken).is_some());
    assert_eq!(gateways.stated(), 0, "the first read behind the take");
}

#[test]
fn a_pass_states_the_count_it_tells_to_the_engine_of_the_replicas_store() {
    let (mut elector, store, gateways, t0) = leading(GRACE);
    let _a = welcomed(&gateways, A, "gateway-a", TERM, t0);
    let _b = welcomed(&gateways, B, "gateway-b", TERM, t0);
    assert_eq!(gateways.sweep(t0 + GRACE - MS), 0);
    assert_eq!(hosts_shown(&store), 0, "no count is stated yet");
    assert_eq!(gateways.sweep(t0 + GRACE), 0);
    assert_eq!(hosts_shown(&store), 2);

    let _c = welcomed(&gateways, C, "gateway-c", TERM, t0 + GRACE);
    assert_eq!(hosts_shown(&store), 2, "at the pass, as the sessions are");
    assert_eq!(gateways.sweep(t0 + GRACE + MS), 0);
    assert_eq!(hosts_shown(&store), 3);

    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(t0 + GRACE + 2 * MS), 0);
    assert_eq!((gateways.stated(), hosts_shown(&store)), (0, 3));
}

fn held_tickets(store: &MemoryStore) -> u64 {
    let mut page = String::new();
    store.with_snapshot(|world| world.applied().render_series(&mut page));
    let prefix = r#"smg_policy_admission_held{admission="batch"} "#;
    page.lines()
        .find_map(|line| line.strip_prefix(prefix))
        .map_or(0, |count| count.parse().expect("a count"))
}

fn decide_held(
    store: &Arc<MemoryStore>,
    objects: &Objects<Members>,
    gateway: GatewayId,
    term: u64,
    id: u8,
    ticket: Option<u64>,
    now: Instant,
) -> Decision {
    decide_held_for("m", (store, objects), (gateway, term), (id, ticket), now)
}

fn decide_held_for(
    model: &str,
    (store, objects): (&Arc<MemoryStore>, &Objects<Members>),
    (gateway, term): (GatewayId, u64),
    (id, ticket): (u8, Option<u64>),
    now: Instant,
) -> Decision {
    let mut frame = slot_tests::frame_for(model, id, u64::from(id));
    frame.facts.as_mut().expect("facts").priority = -1;
    frame.holds_requests = true;
    frame.ticket = ticket;
    let request = Checked::new(frame).expect("valid frame");
    let call = slot_tests::taken_under(&request, gateway, term, now);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let (decision, booked) =
            frame_decision::decide(store, world, objects, &call, &mut frames, &loads, &own)
                .expect("the engine decides");
        let _ = filing::issue(store, world, objects, &call, term, &decision, booked)
            .expect("the store files the lease");
        decision
    })
}

fn saturated_gateways(
    grace: Duration,
) -> (
    Elector,
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    Arc<Gateways>,
    Instant,
) {
    let (elector, store, gateways, t0) = leading(grace);
    let objects = slot_tests::holder(&store);
    slot_tests::ready(&store, &objects, "w0", "m", Role::Single, WireModes::HTTP);
    store
        .apply(slot_tests::holding_requests(1))
        .expect("apply holding spec");
    assert!(taken(&store, TERM, true));
    (elector, store, objects, gateways, t0)
}

#[test]
fn a_closed_fence_drops_held_tickets_without_releasing_leases_or_breaking_grace() {
    let (mut elector, store, objects, gateways, t0) = saturated_gateways(GRACE);
    welcomed(&gateways, A, "gateway-a", TERM, t0).end(t0);
    assert!(matches!(
        decide_held(&store, &objects, A, TERM, 1, None, t0),
        Decision::Pick(_)
    ));
    for id in [2, 3] {
        assert!(matches!(
            decide_held(&store, &objects, A, TERM, id, None, t0),
            Decision::Queue(_)
        ));
    }
    assert_eq!(held_tickets(&store), 2);
    assert_eq!(store.live(A), 1);

    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(t0 + MS), 0);
    assert_eq!(
        held_tickets(&store),
        0,
        "demotion drops held admission tickets"
    );
    assert_eq!(
        store.live(A),
        1,
        "a fenced table keeps gateway leases for grace"
    );
    let late = decide_held(&store, &objects, A, TERM, 4, None, t0 + MS);
    assert!(
        !matches!(late, Decision::Queue(_)) && held_tickets(&store) == 0,
        "a late decision of the ended term files no ticket: {late:?}"
    );

    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("the take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(taken(&store, 2, true));
    assert_eq!(gateways.sweep(retaken), 0);
    assert!(gateways.presence(A, retaken + GRACE - MS).is_some());
    assert!(matches!(
        decide_held(&store, &objects, A, 2, 5, None, retaken),
        Decision::Queue(_)
    ));
    assert_eq!(held_tickets(&store), 1);
}

#[test]
fn a_clock_expired_fence_keeps_tickets_for_late_renewal_then_drops_on_release() {
    let (mut elector, store, objects, gateways, t0) = saturated_gateways(GRACE);
    let _seat = welcomed(&gateways, A, "gateway-a", TERM, t0);
    assert!(matches!(
        decide_held(&store, &objects, A, TERM, 1, None, t0),
        Decision::Pick(_)
    ));
    assert!(matches!(
        decide_held(&store, &objects, A, TERM, 2, None, t0),
        Decision::Queue(_)
    ));
    assert_eq!(held_tickets(&store), 1);

    let closed = t0 + PATIENT.renew_deadline + MS;
    assert_eq!(gateways.sweep(closed), 0);
    assert_eq!(
        held_tickets(&store),
        1,
        "clock expiry alone keeps tickets while same-term renewal can still land"
    );

    let landed = closed + GRACE;
    assert_eq!(
        elector.tick(landed).expect("late renewal"),
        TickOutcome::Renewed { term: TERM }
    );
    assert_eq!(gateways.sweep(landed), 0);
    assert!(matches!(
        decide_held(&store, &objects, A, TERM, 3, None, landed),
        Decision::Queue(_)
    ));
    assert_eq!(held_tickets(&store), 2);

    let expired_again = landed + PATIENT.renew_deadline + MS;
    assert_eq!(gateways.sweep(expired_again), 0);
    assert!(elector.release().expect("the release"));
    assert_eq!(gateways.sweep(expired_again + MS), 0);
    assert_eq!(
        held_tickets(&store),
        0,
        "explicit release after clock expiry still drops held tickets"
    );
}

#[test]
fn a_delayed_demotion_from_an_older_term_does_not_drain_a_newer_terms_tickets() {
    let (mut elector, store, objects, gateways, t0) = saturated_gateways(GRACE);
    assert!(elector.release().expect("term 1 release"));

    let retaken = t0 + 3 * GRACE;
    assert_eq!(
        elector.tick(retaken).expect("term 2 take"),
        TickOutcome::Acquired { term: 2 }
    );
    assert!(taken(&store, 2, true));

    let _seat = welcomed(&gateways, A, "gateway-a", 2, retaken);
    let session_turns = store.with_snapshot(|world| world.front().turned_of(A));
    assert!(matches!(
        decide_held(&store, &objects, A, 2, 1, None, retaken),
        Decision::Pick(_)
    ));
    assert!(matches!(
        decide_held(&store, &objects, A, 2, 2, None, retaken),
        Decision::Queue(_)
    ));
    assert_eq!(held_tickets(&store), 1);

    store.with_snapshot(|world| world.front().lead_left(TERM));
    assert_eq!(
        held_tickets(&store),
        1,
        "delayed demotion of an older term must not drain a newer term's held tickets"
    );
    let current_turns = store.with_snapshot(|world| world.front().turned_of(A));
    assert!(
        Arc::ptr_eq(&session_turns, &current_turns),
        "delayed demotion of an older term must not clear a newer term's Turned list"
    );

    assert!(elector.release().expect("term 2 release"));
    assert_eq!(gateways.sweep(retaken + MS), 0);
    assert_eq!(
        held_tickets(&store),
        0,
        "current term demotion still drops its own held tickets"
    );
}

#[tokio::test(start_paused = true)]
async fn a_controller_wake_grants_a_first_fit_follower_after_starved_promotion_before_the_sweep() {
    use crate::{
        document::spec::Admission,
        service::controller::{frame_loads::tests::silent, lifecycle},
        stages::registry::StageRegistry,
        store::Hand,
        tracking::lease::{ReleaseReason, Said, Side},
    };

    let (_elector, store, gateways, _) = leading(GRACE);
    let objects = slot_tests::holder(&store);
    assert!(lifecycle::tells(&store, &objects, silent()));
    slot_tests::ready(&store, &objects, "w0", "m", Role::Single, WireModes::HTTP);
    slot_tests::ready(&store, &objects, "w1", "m", Role::Single, WireModes::HTTP);

    let mut document = PolicySpec::preset("round_robin").expect("preset");
    document.generation = 1;
    let admission: Admission = serde_json::from_value(serde_json::json!({
        "load_limits": {
            "single": [{
                "limit": 10,
                "metrics": [{ "name": "sent.tokens" }],
                "reopen_at_percent": 100,
            }],
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": [
                {
                    "priority": -10,
                    "size": 8,
                    "timeout_ms": 100,
                    "starvation_threshold_ms": 60,
                    "order": "first-fit",
                },
                { "priority": -100, "size": 8, "timeout_ms": 1000 },
            ],
        },
    }))
    .expect("valid admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]).expect("valid spec");
    store.apply(spec).expect("apply spec");
    assert!(taken(&store, TERM, true));

    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let sweeper = Arc::clone(&gateways);
    task.spawn(async move { sweeper.run(stopped).await });
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }

    let decide = |gateway: GatewayId, priority: i32, tokens: u32, id: u8| {
        let mut frame = slot_tests::frame_for("m", id, u64::from(id));
        let facts = frame.facts.as_mut().expect("facts");
        facts.priority = priority;
        facts.prompt_tokens = tokens;
        frame.holds_requests = true;
        let request = Checked::new(frame).expect("valid frame");
        let now = tokio::time::Instant::now().into_std();
        let call = slot_tests::taken_under(&request, gateway, TERM, now);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        store.deciding(|world| {
            let (decision, booked) =
                frame_decision::decide(&store, world, &objects, &call, &mut frames, &loads, &own)
                    .expect("engine decides");
            let lease = filing::issue(&store, world, &objects, &call, TERM, &decision, booked)
                .expect("store files lease");
            (decision, lease)
        })
    };

    let turns_a = store.with_snapshot(|world| world.front().turned_of(A));
    let turns_b = store.with_snapshot(|world| world.front().turned_of(B));

    let (_, l0a) = decide(C, -10, 5, 1);
    let (_, l1a) = decide(C, -10, 5, 2);
    let (_, l0b) = decide(C, -10, 5, 3);
    let (_, l1b) = decide(C, -10, 5, 4);
    assert!(l0a.is_some() && l1a.is_some());
    let l0b = l0b.expect("w0 10/10");
    let l1b = l1b.expect("w1 10/10");

    let Decision::Queue(head_8) = decide(A, -10, 8, 5).0 else {
        panic!("8-token head must queue");
    };

    tokio::time::advance(Duration::from_millis(40)).await;
    let Decision::Queue(follower_2) = decide(B, -10, 2, 6).0 else {
        panic!("2-token follower must queue");
    };

    tokio::time::advance(Duration::from_millis(15)).await;
    let hand = Hand::new(C);
    store.hand(
        &hand,
        l0b.id,
        Said::Released(Some(Side::Single), ReleaseReason::Abandoned),
    );
    store.hand(
        &hand,
        l1b.id,
        Said::Released(Some(Side::Single), ReleaseReason::Abandoned),
    );
    store.hand_back(hand);
    assert!(turns_a.take().is_empty(), "8 tokens does not fit");
    assert!(
        turns_b.take().is_empty(),
        "passing stopped at half timeout (50 ms)"
    );

    tokio::time::advance(Duration::from_millis(5)).await;
    assert!(matches!(decide(D, -100, 2, 7).0, Decision::Queue(_)));
    assert_eq!(turns_a.take(), [head_8.ticket], "head promoted at 60 ms");

    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(
        turns_b.take(),
        [follower_2.ticket],
        "controller task must wake runnable 2-token follower off-request before the 1 s sweep"
    );

    stop.send_replace(true);
    timeout(Duration::from_secs(5), task.join_next())
        .await
        .expect("task ends")
        .expect("one task")
        .expect("clean stop");
}

/// The table's own tick is a tenth of the grace period: four seconds here.
#[tokio::test(start_paused = true)]
async fn a_held_request_gets_its_turn_within_100_ms_of_a_workers_recovery() {
    let (_elector, store, gateways, _) = leading(4 * GRACE);
    let objects = slot_tests::holder(&store);
    let worker = slot_tests::ready(&store, &objects, "w0", "m", Role::Single, WireModes::HTTP);
    let status = |to| stand(&objects, &store, worker, to);
    store
        .apply(slot_tests::holding_requests(1))
        .expect("apply holding spec");
    assert!(taken(&store, TERM, true));
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let sweeper = Arc::clone(&gateways);
    task.spawn(async move { sweeper.run(stopped).await });
    tokio::time::sleep(MS).await;

    status(WorkerStatus::NotReady);
    let now = tokio::time::Instant::now().into_std();
    let Decision::Queue(waits) = decide_held(&store, &objects, A, TERM, 1, None, now) else {
        panic!("no worker is ready");
    };
    let turns = store.with_snapshot(|world| world.front().turned_of(A));
    tokio::time::sleep(250 * MS).await;
    assert!(turns.take().is_empty(), "no worker is ready yet");
    status(WorkerStatus::Ready);
    tokio::time::sleep(100 * MS).await;
    assert_eq!(turns.take(), [waits.ticket]);

    stop.send_replace(true);
    timeout(Duration::from_secs(5), task.join_next())
        .await
        .expect("task ends")
        .expect("one task")
        .expect("clean stop");
}

/// The table's own tick is due each second here, with the tenth early check.
#[tokio::test(start_paused = true)]
async fn an_early_check_and_a_sweep_due_together_behind_a_reload_give_one_turn() {
    let (_elector, store, gateways, _) = leading(GRACE);
    let objects = slot_tests::holder(&store);
    let ready = |name, model| {
        slot_tests::ready(&store, &objects, name, model, Role::Single, WireModes::HTTP)
    };
    let (worker, idle) = (ready("w0", "m"), ready("w1", "other"));
    let holding = |generation| {
        let spec = slot_tests::holding_requests(generation);
        store.apply(spec).expect("apply holding spec");
    };
    holding(1);
    assert!(taken(&store, TERM, true));
    let (stop, stopped) = watch::channel(false);
    let mut task = JoinSet::new();
    let sweeper = Arc::clone(&gateways);
    task.spawn(async move { sweeper.run(stopped).await });
    tokio::time::sleep(MS).await;

    stand(&objects, &store, worker, WorkerStatus::NotReady);
    tokio::time::sleep(950 * MS).await;
    let now = tokio::time::Instant::now().into_std();
    for id in [1, 2] {
        let held = decide_held(&store, &objects, A, TERM, id, None, now);
        assert!(matches!(held, Decision::Queue(_)), "no worker is ready");
    }
    let turns = store.with_snapshot(|world| world.front().turned_of(A));
    holding(2);
    tokio::time::sleep(60 * MS).await;
    assert_eq!(turns.take().len(), 1, "no request has asked the list");
    let now = tokio::time::Instant::now().into_std();
    let other = decide_held_for("other", (&store, &objects), (A, TERM), (3, None), now);
    let picked = other
        .pick()
        .and_then(|pick| pick.targets.first().map(|target| target.id));
    assert_eq!(picked, Some(idle), "over the list that joined");
    tokio::time::sleep(900 * MS).await;
    assert_eq!(turns.take().len(), 0, "another model's list gives none");

    stop.send_replace(true);
    timeout(Duration::from_secs(5), task.join_next())
        .await
        .expect("task ends")
        .expect("one task")
        .expect("clean stop");
}

impl Gateways {
    pub(crate) fn table_locked(&self) -> bool {
        self.table.is_locked()
    }
}
