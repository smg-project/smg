//! For local placement after a controller miss, count the reason at send time, once per request
//! even for a pair. Controller placements, refusals, queues and direct calls without a miss reason
//! do not count.

use super::{
    held_lists::{held_pair, pair_held},
    *,
};
use crate::engine::ByHost;

const FAMILY: &str = "smg_policy_placed_without_controller_total";

fn page(host: &Host) -> String {
    let mut out = String::new();
    host.engine.render_series(&mut out);
    out
}

fn by_host(host: &Host, reason: &str) -> u64 {
    let row = format!("{FAMILY}{{reason=\"{reason}\"}} ");
    let page = page(host);
    let count = page.lines().find_map(|line| line.strip_prefix(&row));
    count.map_or(0, |count| count.parse().expect("a count"))
}

fn written(host: &Host, reasons: &[&str]) -> bool {
    let page = page(host);
    let heads = [
        format!("# HELP {FAMILY} "),
        format!("# TYPE {FAMILY} counter"),
    ];
    let once = |head: &String| page.lines().filter(|line| line.starts_with(head)).count() == 1;
    let rows = page
        .lines()
        .filter(|line| line.starts_with(&format!("{FAMILY}{{")));
    let listed = |line: &str| {
        reasons
            .iter()
            .any(|reason| line.contains(&format!("\"{reason}\"")))
    };
    heads.iter().all(once) && rows.clone().count() == reasons.len() && rows.into_iter().all(listed)
}

/// The two sides lack a common controller runtime number, so the call skips the ask.
#[tokio::test(start_paused = true)]
async fn not_asked_counts_a_request_the_call_asks_of_no_controller() {
    let mut peer = Peer::speaking(4, 3);
    peer.read_hello().await;
    let off = (TOLD_OTHER, 0, 9);
    let rows = [(TOLD, 0, 5), off, (TOLD_OTHER, 0, 5), off];
    let pair = held_pair(paired(), &peer, 2, &rows);
    let host = &pair.host;
    let request = pair_held(ID, pair.lists(&Open), 5);
    assert!(host.engine.place(&request).is_ok(), "the engine's own call");
    assert!(!page(host).contains(FAMILY), "no asked call, no family");

    let no_list = PlaceRequest::of(MODEL, WorkerLists::None);
    assert!(host.ask(&no_list).await.place(&no_list).is_err());
    assert!(!page(host).contains(FAMILY), "a refusal counts nothing");
    let asked = host.ask(&request).await;
    assert!(asked.unavailable().is_none(), "the call's own rule");
    let placed = asked.place(&request).expect("a pair");
    assert_eq!(by_host(host, "not-asked"), 0, "a selection counts nothing");
    assert!(sent(placed).decode.is_some());
    assert_eq!(by_host(host, "not-asked"), 1, "a pair counts once");
    assert!(written(host, &["not-asked"]));
}

#[tokio::test(start_paused = true)]
async fn no_session_counts_a_request_whose_link_holds_none() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    peer.end_session().await;
    let asked = host.ask(&host.request()).await;
    assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    assert_eq!(by_host(&host, "no-session"), 1);
    assert!(written(&host, &["no-session"]));
}

#[tokio::test(start_paused = true)]
async fn late_counts_an_ask_with_no_answer_in_its_wait() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let late = timeout(PATIENCE, host.ask(&host.request()));
    let asked = late.await.expect("the wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    assert_eq!(by_host(&host, "late"), 1);
    assert!(written(&host, &["late"]));
}

/// The busy reason and retry delay do not affect the label.
#[tokio::test(start_paused = true)]
async fn busy_counts_a_request_its_controller_leaves_to_its_host() {
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let (_, asked) = host
        .asked(&mut peer, &host.request(), pick_of(&[host.rows[1]]))
        .await;
    assert_eq!(
        asked.place(&host.request()).expect("a placement").profile,
        "controller"
    );
    let unpicked = |outcome| {
        Answer::Decision(proto::Decision {
            outcome: Some(outcome),
            ..proto::Decision::default()
        })
    };
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        ..proto::Shed::default()
    };
    for told in [
        unpicked(Told::Shed(shed)),
        unpicked(Told::Queue(proto::Queue::default())),
    ] {
        let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
        assert!(asked.place(&host.request()).is_err(), "the refusal");
    }
    assert!(!page(&host).contains(FAMILY), "an answer counts nothing");

    let busy = |reason: BusyReason, retry_after_micros| {
        Answer::Busy(proto::Busy {
            reason: reason.into(),
            retry_after_micros,
        })
    };
    for told in [
        busy(BusyReason::QueueDepth, 700),
        busy(BusyReason::Unspecified, 0),
    ] {
        let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
        assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    }
    assert_eq!(by_host(&host, "busy"), 2);
    assert!(written(&host, &["busy"]));
}

#[tokio::test(start_paused = true)]
async fn no_credit_counts_an_ask_on_a_stream_with_none() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let late = timeout(PATIENCE, host.ask(&host.request()));
    drop(late.await.expect("the wait ends the ask"));
    let other = PlaceRequest {
        request_id: Some("\u{2}"),
        ..host.request()
    };
    let asked = host.ask(&other).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    assert!(host.decided_itself(&sent(asked.place(&other).expect("a placement"))));
    assert_eq!(by_host(&host, "no-credit"), 1);
    assert!(written(&host, &["no-credit"]));
}

/// Carry the first ask's reason through the wait for a prefill slot.
#[tokio::test(start_paused = true)]
async fn late_counts_a_pair_that_waits_for_a_prefill_slot_when_it_is_placed() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 1, 0, &peer);
    let full = Gate {
        full: 0,
        no_room: usize::MAX,
        asked: RefCell::default(),
    };
    let stated = PairHost::request(ID, pair.lists(&full));
    let late = timeout(PATIENCE, pair.host.ask(&stated));
    let asked = late.await.expect("the wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let why = asked.by_host();
    assert_eq!(asked.place(&stated).err(), Some(Unplaced::PrefillsFull));
    assert_eq!(by_host(&pair.host, "late"), 0, "a wait counts nothing");
    let at_the_slot = PlaceRequest {
        without_controller: why,
        ..PairHost::request(ID, pair.lists(&Open))
    };
    sent(
        pair.host
            .engine
            .place(&at_the_slot)
            .expect("placed at the slot"),
    );
    assert_eq!(by_host(&pair.host, "late"), 1, "sent from the slot");
}

#[tokio::test(start_paused = true)]
async fn the_engines_own_call_counts_the_miss_its_request_states() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    assert!(host.engine.place(&host.request()).is_ok());
    assert!(!page(&host).contains(FAMILY), "no miss stated");
    let again = PlaceRequest {
        without_controller: Some(ByHost::NoSession),
        ..host.request()
    };
    let placed = host.engine.place(&again).expect("a placement");
    assert!(!page(&host).contains(FAMILY), "a selection counts nothing");
    sent(placed);
    assert_eq!(by_host(&host, "no-session"), 1);
    assert!(written(&host, &["no-session"]));
}

#[tokio::test(start_paused = true)]
async fn in_flight_counts_an_ask_under_an_id_still_out() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let late = timeout(PATIENCE, host.ask(&host.request()));
    drop(late.await.expect("the wait ends the ask"));
    let asked = host.ask(&host.request()).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::InFlight)));
    assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    assert_eq!(by_host(&host, "in-flight"), 1);
    assert!(written(&host, &["in-flight"]));
}

/// An ask whose answer could not be read counts under `unsent`.
#[tokio::test(start_paused = true)]
async fn unsent_counts_an_ask_that_could_not_leave() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let unread = Answer::Decision(proto::Decision::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), unread).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Unsent(_))));
    assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    assert_eq!(by_host(&host, "unsent"), 1);
    assert!(written(&host, &["unsent"]));
}

/// The deadline is the lease's dispatch deadline.
#[tokio::test(start_paused = true)]
async fn past_deadline_counts_an_answer_held_past_its_lease() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let late = spanning(pick_of(&[host.rows[1]]), 0);
    let (_, asked) = host.asked(&mut peer, &host.request(), late).await;
    assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    assert_eq!(by_host(&host, "past-deadline"), 1);

    let pair = PairHost::of(paired(), 2, 0, &peer);
    let stated = PairHost::request("\u{2}", pair.lists(&Open));
    let late = spanning(pairs_of(&[pair.rows(1)]), 0);
    let (_, asked) = pair.host.asked(&mut peer, &stated, late).await;
    assert!(sent(asked.place(&stated).expect("a pair")).decode.is_some());
    assert_eq!(
        by_host(&pair.host, "past-deadline"),
        1,
        "a pair counts once"
    );
    assert!(written(&pair.host, &["past-deadline"]));
}

#[tokio::test(start_paused = true)]
async fn no_target_held_counts_an_answer_none_of_whose_targets_holds() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let (_, asked) = host
        .asked(&mut peer, &host.request(), pick_of(&[WorkerId(999)]))
        .await;
    assert!(host.decided_itself(&sent(asked.place(&host.request()).expect("a placement"))));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert_eq!(by_host(&host, "no-target-held"), 1);
    assert!(written(&host, &["no-target-held"]));
}

#[tokio::test(start_paused = true)]
async fn a_placed_from_a_host_placed_unleased_request_keeps_its_count_and_tells_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::of(preset("power_of_two"), 3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(placement.owes_events() && !placement.leased());
    assert!(placement.decode.is_none() && placement.routing_key.is_none());
    let next = host.engine.own_id().0;
    let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    let at = host
        .workers
        .iter()
        .position(listed)
        .expect("a listed worker");
    let taken = placement.id();
    let counted = || unleased::counted(host.engine, taken).0[0];

    let placed = Placed::try_from(placement).expect("single placement");
    assert_eq!(by_host(&host, "busy"), 0, "selection alone counts nothing");
    placed.take_count().count();
    placed.take_count().count();
    assert_eq!(by_host(&host, "busy"), 1, "take_count counts once");
    assert!(written(&host, &["busy"]));

    let guard = placed.guard_keeping_end(None);
    assert_eq!(counted(), 1, "the send is counted once");
    assert!(silent(&mut peer), "no dispatch is said");
    placed.ended(200, || true);
    drop(guard);

    let told = told_of(report(&mut peer).await);
    assert_eq!(told.served, host.rows[at].0);
    assert_eq!(told.lease_id, next - 1, "one of the engine's count");
    assert_eq!(counted(), 1, "an end counts nothing more");
    assert!(silent(&mut peer));
}
