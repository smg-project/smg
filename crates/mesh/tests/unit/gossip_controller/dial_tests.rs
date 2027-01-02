use std::{
    collections::{BTreeMap, HashMap, HashSet},
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use parking_lot::RwLock;
use tokio::{
    net::TcpSocket,
    sync::{oneshot, watch, Mutex},
};

use super::{
    join_peer_name, ClusterState, DialOutcome, DialResult, DialTarget, Dialer, GossipController,
    JoinState, NodeState, NodeStatus, PeerKey, Probe, RetryManager, INIT_PEER_NAME,
};
use crate::service::gossip::{gossip_server::Gossip, GossipMessage};

fn ready_pod(state: &RwLock<BTreeMap<String, NodeState>>, name: &str, address: &str) -> bool {
    let address = address.to_string();
    let pod = crate::membership::Write::Ready { name, address };
    crate::membership::write_member(&mut state.write(), "self", pod).is_some()
}

fn probe_reports(own: &NodeState) -> NodeState {
    let mut own = own.clone();
    own.metadata.retain(|key, _| {
        ["pod-seen:", "pod-end", "name-of:"]
            .iter()
            .all(|mark| !key.starts_with(mark))
    });
    own
}

fn node(name: &str) -> NodeState {
    NodeState {
        name: name.to_string(),
        address: "127.0.0.1:1".to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::new(),
    }
}

fn at(name: &str, port: u16) -> NodeState {
    NodeState {
        address: format!("127.0.0.1:{port}"),
        ..node(name)
    }
}

impl GossipController {
    fn probe_targets(&self) -> BTreeMap<String, NodeState> {
        self.round_targets(&mut JoinState::new(0))
    }
}

fn join_state(unprobed: &[usize]) -> JoinState {
    let set: HashSet<usize> = unprobed.iter().copied().collect();
    JoinState {
        unprobed: set.clone(),
        unjoined: set,
        cursor: 0,
    }
}

fn join_at(cursor: usize) -> JoinState {
    JoinState {
        unprobed: HashSet::new(),
        unjoined: HashSet::new(),
        cursor,
    }
}

fn round_peer(
    node: &GossipController,
    round: u64,
    join: &mut JoinState,
    retries: &HashMap<PeerKey, RetryManager>,
) -> Option<DialTarget> {
    let targets = node.round_targets(join);
    node.peer_to_dial(&targets, round, join, retries)
}

/// A connect that answers or refuses, counting its calls.
fn connect(
    calls: &Arc<AtomicUsize>,
    answer: bool,
) -> impl FnOnce() -> std::future::Ready<anyhow::Result<DialResult>> {
    let calls = Arc::clone(calls);
    move || {
        calls.fetch_add(1, Ordering::Relaxed);
        std::future::ready(if answer {
            Ok(DialResult::Live)
        } else {
            Err(anyhow::anyhow!("refused"))
        })
    }
}

#[tokio::test]
async fn a_dial_connects_fails_or_backs_off_and_the_retry_state_follows() {
    let mut retry_managers = HashMap::new();
    let peer = PeerKey::Member("peer-a".into());
    let calls = Arc::new(AtomicUsize::new(0));
    let member_present = || true;

    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer,
        connect(&calls, true),
        member_present,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Connected { live: true }),
        "{outcome:?}"
    );
    assert_eq!(retry_managers[&peer].attempt_count(), 0);

    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer,
        connect(&calls, false),
        member_present,
    )
    .await;
    match outcome {
        DialOutcome::Failed {
            attempt,
            next_delay,
            ..
        } => {
            assert_eq!(attempt, 1);
            assert_eq!(next_delay, Duration::from_secs(1));
        }
        other => panic!("expected a failure, got {other:?}"),
    }
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer,
        connect(&calls, true),
        member_present,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::BackingOff { next_delay } if next_delay == Duration::from_secs(1)),
        "{outcome:?}"
    );
    assert_eq!(
        calls.load(Ordering::Relaxed),
        2,
        "a dial in backoff runs no connect"
    );
    assert_eq!(retry_managers[&peer].attempt_count(), 1);

    retry_managers
        .get_mut(&peer)
        .expect("member retry")
        .last_attempt = Some(Instant::now() - Duration::from_secs(2));
    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer,
        connect(&calls, true),
        member_present,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Connected { live: true }),
        "{outcome:?}"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 3);
    assert_eq!(retry_managers[&peer].attempt_count(), 0);
    assert!(retry_managers[&peer].should_retry());
}

#[tokio::test]
async fn the_join_peer_answering_alone_records_an_attempt() {
    let mut retry_managers = HashMap::new();
    let join_peer = PeerKey::Join(0);
    let calls = Arc::new(AtomicUsize::new(0));

    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &join_peer,
        connect(&calls, true),
        || false,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::JoinPeerAlone { next_delay } if next_delay == Duration::from_secs(1)),
        "{outcome:?}"
    );
    assert_eq!(retry_managers[&join_peer].attempt_count(), 1);
    assert!(!retry_managers[&join_peer].should_retry());

    retry_managers
        .get_mut(&join_peer)
        .expect("join retry")
        .last_attempt = Some(Instant::now() - Duration::from_secs(2));
    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &join_peer,
        connect(&calls, true),
        || true,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Connected { live: true }),
        "{outcome:?}"
    );
    assert_eq!(retry_managers[&join_peer].attempt_count(), 0);
    assert_eq!(calls.load(Ordering::Relaxed), 2);

    let self_alone = GossipController::dial_with_backoff(
        &mut retry_managers,
        &join_peer,
        || std::future::ready(Ok(DialResult::SelfAlive)),
        || false,
    )
    .await;
    assert!(
        matches!(self_alone, DialOutcome::JoinPeerAlone { .. }),
        "{self_alone:?}"
    );
    retry_managers
        .get_mut(&join_peer)
        .expect("join retry")
        .last_attempt = Some(Instant::now() - Duration::from_secs(2));
    let self_with_member = GossipController::dial_with_backoff(
        &mut retry_managers,
        &join_peer,
        || std::future::ready(Ok(DialResult::SelfAlive)),
        || true,
    )
    .await;
    assert!(
        matches!(self_with_member, DialOutcome::Connected { live: true }),
        "{self_with_member:?}"
    );
    assert_eq!(retry_managers[&join_peer].attempt_count(), 0);
}

#[tokio::test]
async fn every_join_peer_is_dialed_under_its_own_retry_state() {
    assert_eq!(join_peer_name(0), INIT_PEER_NAME);
    assert_eq!(join_peer_name(2), "init_peer_2");

    let calls = Arc::new(AtomicUsize::new(0));
    let no_retries = HashMap::new();
    for (index, name) in [(0, "init_peer"), (1, "init_peer_1"), (0, "init_peer_other")] {
        let round = u64::try_from(index).expect("join index");
        let mut join_cursor = join_at(index);
        let (controller, state, _) = controller_with_peer(node(name));
        let member = controller
            .peer_to_dial(
                &controller.probe_targets(),
                round,
                &mut join_cursor,
                &no_retries,
            )
            .expect("member");
        state.write().remove(name);
        let join = controller
            .peer_to_dial(
                &controller.probe_targets(),
                round,
                &mut join_cursor,
                &no_retries,
            )
            .expect("configured join peer");
        let mut retries = HashMap::new();
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &join.key,
            connect(&calls, true),
            || false,
        )
        .await;
        assert!(
            matches!(outcome, DialOutcome::JoinPeerAlone { .. }),
            "{outcome:?}"
        );
        assert_eq!(retries.len(), 1);
        assert_eq!(join.key, PeerKey::Join(index));
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &member.key,
            connect(&calls, true),
            || false,
        )
        .await;
        assert!(
            matches!(outcome, DialOutcome::Connected { live: true }),
            "{name} {outcome:?}"
        );
        assert_eq!(retries[&join.key].attempt_count(), 1);
        assert_eq!(retries[&member.key].attempt_count(), 0);
        controller.periodic_gc(60, &mut retries);
        assert!(retries.contains_key(&join.key));
        assert!(!retries.contains_key(&member.key));
    }
}

/// While the table holds nobody to probe, the rounds dial the configured
/// join peers in turn, each under its placeholder; a member in the table
/// comes after a join peer not dialed yet, unless it answers at that peer's address.
#[test]
fn the_rounds_dial_the_join_peers_in_turn_while_the_table_is_empty() {
    let seeds: Vec<SocketAddr> = vec![
        "127.0.0.1:1".parse().unwrap(),
        "127.0.0.1:2".parse().unwrap(),
        "127.0.0.1:3".parse().unwrap(),
    ];
    let state = Arc::new(RwLock::new(BTreeMap::new()));
    let controller = GossipController::new(
        Arc::clone(&state),
        "127.0.0.1:9".parse().unwrap(),
        "self",
        seeds.clone(),
        Dialer::new(None),
        Arc::default(),
    );
    let nobody = BTreeMap::new();
    let no_retries = HashMap::new();

    let mut join = join_at(0);
    let dialed: Vec<(String, String)> = (0..6)
        .map(|round| {
            let peer = controller
                .peer_to_dial(&nobody, round, &mut join, &no_retries)
                .expect("a join peer to dial");
            (peer.node.name, peer.node.address)
        })
        .collect();
    assert_eq!(
        dialed,
        vec![
            ("init_peer".to_string(), seeds[0].to_string()),
            ("init_peer_1".to_string(), seeds[1].to_string()),
            ("init_peer_2".to_string(), seeds[2].to_string()),
            ("init_peer".to_string(), seeds[0].to_string()),
            ("init_peer_1".to_string(), seeds[1].to_string()),
            ("init_peer_2".to_string(), seeds[2].to_string()),
        ],
        "the entries are dialed in turn, round by round"
    );

    // `peer-a` is live at the first join peer's address.
    let members = BTreeMap::from([("peer-a".to_string(), node("peer-a"))]);
    type Case<'a> = (&'a BTreeMap<String, NodeState>, u64, &'a [usize], &'a str);
    let table_cases: [Case<'_>; 6] = [
        (&members, 0, &[2, 1], "init_peer_1"),
        (&members, 0, &[2], "init_peer_2"),
        (&members, 0, &[], "peer-a"),
        (&members, 0, &[0], "peer-a"),
        (&members, 0, &[0, 2], "init_peer_2"),
        (&nobody, 3, &[2], "init_peer_2"),
    ];
    let first = table_cases.map(|(table, round, join_peers, _)| {
        state.write().clone_from(table);
        let peer = round_peer(&controller, round, &mut join_state(join_peers), &no_retries);
        peer.expect("a peer").node.name
    });
    assert_eq!(
        first,
        table_cases.map(|(.., peer)| peer),
        "a join peer not dialed yet comes first, but for one a live member answers at"
    );

    // Synthetic restart-only targets alternate with join turns.
    let gone = NodeState {
        status: NodeStatus::Down as i32,
        ..node("gone")
    };
    let restart = BTreeMap::from([("gone".to_string(), gone)]);
    let restart_cases: [(u64, &[usize], &str); 2] = [(4, &[1], "init_peer_1"), (1, &[1], "gone")];
    let restart_picks = restart_cases.map(|(round, join_peers, _)| {
        controller
            .peer_to_dial(&restart, round, &mut join_state(join_peers), &no_retries)
            .expect("a peer")
            .node
            .name
    });
    assert_eq!(
        restart_picks,
        restart_cases.map(|(.., peer)| peer),
        "unprobed join peers lead even turns; restarts keep odd turns"
    );

    let alone = GossipController::new(
        Arc::new(RwLock::new(BTreeMap::new())),
        "127.0.0.1:9".parse().unwrap(),
        "self",
        Vec::new(),
        Dialer::new(None),
        Arc::default(),
    );
    assert!(
        alone
            .peer_to_dial(&nobody, 0, &mut join_at(0), &no_retries)
            .is_none(),
        "no join peer configured, nobody to dial"
    );
}

async fn serve_on_listener(
    name: &str,
    listener: tokio::net::TcpListener,
    join: Vec<SocketAddr>,
) -> (GossipController, ClusterState, SocketAddr) {
    use crate::gossip_service::GossipService;

    let addr = listener.local_addr().expect("member socket");
    let own = NodeState {
        address: addr.to_string(),
        ..node(name)
    };
    let state = Arc::new(RwLock::new(BTreeMap::from([(name.to_string(), own)])));
    let server = GossipService::new(Arc::clone(&state), addr, addr, name)
        .prepare(Some(listener))
        .await
        .expect("prepare the member's gossip service");
    #[expect(
        clippy::disallowed_methods,
        reason = "the member serves in the background until the test's runtime ends"
    )]
    tokio::spawn(server.serve(std::future::pending()));
    let dialer = Dialer::new(None);
    let controller =
        GossipController::new(Arc::clone(&state), addr, name, join, dialer, Arc::default());
    (controller, state, addr)
}

/// A member serving pings on loopback, and its controller with `join` for join peers.
async fn serving_member(
    name: &str,
    join: Vec<SocketAddr>,
) -> (GossipController, ClusterState, SocketAddr) {
    use crate::tests::test_utils::bind_node;

    let (listener, _) = bind_node().await;
    serve_on_listener(name, listener, join).await
}

/// C joins B and B joins A, which joins nobody. C's first round comes before
/// B's and puts C in B's table. B's first round still dials A, and B's next
/// probe of C tells C of A: counted in rounds, every table holds the three.
#[tokio::test]
async fn a_member_reached_before_its_first_round_still_dials_its_join_peer() {
    let (_, a_table, a_addr) = serving_member("A", Vec::new()).await;
    let (b, b_table, b_addr) = serving_member("B", vec![a_addr]).await;
    let (c, c_table, _) = serving_member("C", vec![b_addr]).await;
    let held = |table: &ClusterState| table.read().keys().cloned().collect::<Vec<_>>();

    let no_retries = HashMap::new();
    let join = round_peer(&c, 0, &mut JoinState::new(1), &no_retries);
    c.connect_to_peer(&join.expect("C's join peer"))
        .await
        .expect("B answers C");
    assert_eq!(held(&b_table), ["B", "C"], "B after C's first round");

    let first = round_peer(&b, 0, &mut JoinState::new(1), &no_retries);
    b.connect_to_peer(&first.expect("a peer for B's first round"))
        .await
        .expect("B's first dial is answered");
    assert_eq!(held(&a_table), ["A", "B", "C"], "A after B's first round");
    assert_eq!(held(&b_table), ["A", "B", "C"], "B after its first round");

    let c_at_b = b_table.read()["C"].clone();
    b.connect_to_peer(&DialTarget::member(c_at_b))
        .await
        .expect("C answers B");
    assert_eq!(held(&c_table), ["A", "B", "C"], "C after B's probe of it");
}

#[tokio::test]
async fn a_successful_first_join_still_dials_a_second_unheld_join_peer() {
    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let (_, d_table, d_addr) = serving_member("D", Vec::new()).await;
    let (b, b_table, _) = serving_member("B", vec![a_addr, d_addr]).await;
    let held = |table: &ClusterState| table.read().keys().cloned().collect::<Vec<_>>();
    let mut join = JoinState::new(2);
    let no_retries = HashMap::new();

    let first = round_peer(&b, 0, &mut join, &no_retries).expect("first join peer");
    b.connect_to_peer(&first).await.expect("A answers B");
    b.seek(&mut join, &first, &DialOutcome::Connected { live: true });
    assert_eq!(
        join.unprobed,
        HashSet::from([1]),
        "second seed stays pending"
    );

    let second = round_peer(&b, 1, &mut join, &no_retries).expect("second join peer");
    assert_eq!(
        [first.node.name.as_str(), second.node.name.as_str()],
        ["init_peer", "init_peer_1"],
        "B's first two dials"
    );
    b.connect_to_peer(&second).await.expect("D answers B");
    b.seek(&mut join, &second, &DialOutcome::Connected { live: true });
    assert!(join.unprobed.is_empty(), "{:?}", join.unprobed);
    assert_eq!(held(&b_table), ["A", "B", "D"]);
    assert_eq!(held(&d_table), ["A", "B", "D"]);
}

/// Gives `node` one join peer name whose lookups end as `answers` in turn, the last one for good;
/// `None` is a failed lookup. Returns the count of lookups.
fn with_lookups(
    node: GossipController,
    answers: Vec<Option<Vec<SocketAddr>>>,
) -> (GossipController, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let lookups = Arc::clone(&count);
    let mut node = node.with_init_peer_names(vec!["smg:39527".into()]);
    node.look_up = Box::new(move |_| {
        let nth = lookups.fetch_add(1, Ordering::Relaxed);
        let answer = answers[nth.min(answers.len() - 1)].clone();
        let answer = answer.ok_or_else(|| anyhow::anyhow!("no such name"));
        Box::pin(std::future::ready(answer))
    });
    (node, count)
}

/// Runs the node's loop until `scenario` has ended.
async fn run_beside(node: GossipController, scenario: impl std::future::Future<Output = ()>) {
    let (_stop, signal) = watch::channel(false);
    tokio::select! {
        _ = node.event_loop(signal) => panic!("the loop ended without a stop"),
        () = scenario => {}
    }
}

async fn holds(table: &ClusterState, name: &str, limit: u64) {
    use crate::tests::test_utils::wait_for;

    let limit = Duration::from_secs(limit);
    wait_for(|| table.read().contains_key(name), limit, name).await;
}

#[tokio::test]
async fn a_name_that_joined_is_looked_up_again_and_its_failed_address_retried() {
    use crate::tests::test_utils::wait_for;

    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let d_socket = non_listening_socket();
    let d_addr = d_socket.local_addr().expect("D's address");
    let (b, b_table, _) = serving_member("B", Vec::new()).await;
    let answers = vec![Some(vec![a_addr]), Some(vec![a_addr, d_addr])];
    let (b, lookups) = with_lookups(b, answers);
    run_beside(b, async {
        holds(&b_table, "A", 15).await;
        let limit = Duration::from_secs(15);
        wait_for(|| lookups.load(Ordering::Relaxed) > 1, limit, "D is found").await;
        let listener = d_socket.listen(128).expect("D starts listening");
        let _d = serve_on_listener("D", listener, Vec::new()).await;
        holds(&b_table, "D", 15).await;
        assert!(b_table.read().contains_key("A"));
    })
    .await;
}

#[tokio::test]
async fn a_failed_lookup_and_an_empty_answer_are_no_join() {
    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let (_, _, c_addr) = serving_member("C", Vec::new()).await;
    let (b, b_table, _) = serving_member("B", Vec::new()).await;
    b_table.write().insert("C".into(), at("C", c_addr.port()));
    let (b, _) = with_lookups(b, vec![None, Some(Vec::new()), Some(vec![a_addr])]);
    run_beside(b, holds(&b_table, "A", 15)).await;
}

#[tokio::test]
async fn an_address_given_as_a_name_joins_and_leaves_the_rounds_to_the_members() {
    use crate::tests::test_utils::wait_for;

    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let dead = non_listening_socket();
    let dead_addr = dead.local_addr().expect("C's address");
    let (b, b_table, _) = serving_member("B", Vec::new()).await;
    b_table
        .write()
        .insert("C".into(), at("C", dead_addr.port()));
    let b = b.with_init_peer_names(vec![a_addr.to_string()]);
    run_beside(b, async {
        holds(&b_table, "A", 15).await;
        let gone = || b_table.read()["C"].status == NodeStatus::Down as i32;
        wait_for(gone, Duration::from_secs(20), "C is probed").await;
    })
    .await;
}

#[tokio::test]
async fn a_stop_ends_the_dials_by_name_while_a_round_still_dials() {
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let silent_addr = silent.local_addr().expect("bound");
    let (_, a_table, a_addr) = serving_member("A", Vec::new()).await;
    let (b, _, _) = serving_member("B", vec![silent_addr]).await;
    let mut b = b.with_init_peer_names(vec!["smg:39527".into()]);
    let (stop, signal) = watch::channel(false);
    let stopped = signal.clone();
    b.look_up = Box::new(move |_| {
        let found = stopped.borrow().then_some(a_addr);
        Box::pin(std::future::ready(Ok(found.into_iter().collect())))
    });
    let scenario = async {
        let round_dial = silent.accept().await.expect("the round's dial");
        stop.send(true).expect("the loop listens");
        // Two lookups are due while the round waits: 1 s and 3 s after the start.
        tokio::time::sleep(Duration::from_secs(4)).await;
        drop(round_dial);
        drop(silent);
    };
    let (ended, ()) = tokio::join!(b.event_loop(signal), scenario);
    ended.expect("a clean stop");
    assert!(!a_table.read().contains_key("B"), "dialed after the stop");
}

#[tokio::test]
async fn neither_a_silent_address_nor_a_silent_dns_server_holds_up_a_join() {
    // The kernel takes the connect; nobody answers it.
    let silent = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
    let silent_addr = silent.local_addr().expect("bound");
    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let (b, b_table, _) = serving_member("B", Vec::new()).await;
    let (b, _) = with_lookups(b, vec![Some(vec![silent_addr, a_addr])]);
    run_beside(b, holds(&b_table, "A", 8)).await;

    let (mut c, c_table, _) = serving_member("C", vec![a_addr]).await;
    c = c.with_init_peer_names(vec!["smg:39527".into()]);
    c.look_up = Box::new(|_| Box::pin(std::future::pending()));
    run_beside(c, holds(&c_table, "A", 8)).await;
}

#[tokio::test(start_paused = true)]
async fn the_first_count_waits_for_the_first_lookup_of_each_name() {
    let (mut b, _, _) = controller_with_peer(node("nobody"));
    b.state.write().clear();
    b.init_peers.clear();
    b = b.with_init_peer_names(vec!["gone:39527".into(), "slow:39527".into()]);
    b.look_up = Box::new(|name| {
        Box::pin(async move {
            if name.starts_with("slow") {
                tokio::time::sleep(Duration::from_secs(6)).await;
            }
            Err(anyhow::anyhow!("no such name"))
        })
    });
    let sought = Arc::clone(&b.peers_sought);
    run_beside(b, async {
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert!(!sought.load(Ordering::Acquire), "one lookup has not ended");
        tokio::time::sleep(Duration::from_secs(3)).await;
        assert!(sought.load(Ordering::Acquire), "both have failed once");
    })
    .await;
}

#[tokio::test]
async fn a_dial_by_name_skips_a_held_address_and_opens_no_stream() {
    let silent = std::net::TcpListener::bind("127.0.0.1:0").expect("a port");
    let c_addr = silent.local_addr().expect("bound");
    let (_, _, b_addr) = serving_member("B", Vec::new()).await;
    let (a, a_table, _) = serving_member("A", Vec::new()).await;
    a_table.write().insert("C".into(), at("C", c_addr.port()));
    let skipped = a.introduce("smg:39527", c_addr);
    tokio::time::timeout(Duration::from_secs(2), skipped)
        .await
        .expect("C is held, and not dialed");

    assert!(a.should_initiate_connection("B"));
    a.introduce("smg:39527", b_addr).await;
    assert!(a_table.read().contains_key("B"));
    assert!(
        a.sync_connections.lock().await.is_empty(),
        "a second dialer"
    );
}

async fn serve_headers_then_stall(
    listener: tokio::net::TcpListener,
    headers_sent: oneshot::Sender<()>,
    cancelled: oneshot::Sender<tokio::time::Instant>,
) -> Result<(), String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let (mut stream, _) = listener
        .accept()
        .await
        .map_err(|e| format!("accept: {e}"))?;
    let mut preface = [0u8; 24];
    stream
        .read_exact(&mut preface)
        .await
        .map_err(|e| format!("preface: {e}"))?;
    stream
        .write_all(&[0, 0, 0, 4, 0, 0, 0, 0, 0])
        .await
        .map_err(|e| format!("settings: {e}"))?;
    let mut headers_sent = Some(headers_sent);
    let mut cancelled = Some(cancelled);
    let mut ping_stream = None;
    let mut frame = [0u8; 9];
    loop {
        if let Err(e) = stream.read_exact(&mut frame).await {
            if cancelled.is_some() {
                return Err(format!("client disconnected before cancelling stream: {e}"));
            }
            break;
        }
        let len =
            (usize::from(frame[0]) << 16) | (usize::from(frame[1]) << 8) | usize::from(frame[2]);
        let mut payload = vec![0u8; len];
        if let Err(e) = stream.read_exact(&mut payload).await {
            if cancelled.is_some() {
                return Err(format!("client disconnected mid-frame: {e}"));
            }
            break;
        }
        let sid = [frame[5] & 0x7f, frame[6], frame[7], frame[8]];
        match (frame[3], frame[4]) {
            (4, flags) if flags & 1 == 0 => {
                if let Err(e) = stream.write_all(&[0, 0, 0, 4, 1, 0, 0, 0, 0]).await {
                    if cancelled.is_some() {
                        return Err(format!("settings ack: {e}"));
                    }
                    break;
                }
            }
            (6, flags) if flags & 1 == 0 && payload.len() == 8 => {
                if let Err(e) = stream.write_all(&[0, 0, 8, 6, 1, 0, 0, 0, 0]).await {
                    if cancelled.is_some() {
                        return Err(format!("ping ack header: {e}"));
                    }
                    break;
                }
                if let Err(e) = stream.write_all(&payload).await {
                    if cancelled.is_some() {
                        return Err(format!("ping ack payload: {e}"));
                    }
                    break;
                }
            }
            (1, _) => {
                if ping_stream.is_some() {
                    return Err("client sent a second request to the stalled peer".into());
                }
                ping_stream = Some(sid);
                let hpack = b"\x88\x0f\x10\x10application/grpc";
                let resp = [
                    0,
                    0,
                    u8::try_from(hpack.len()).expect("header length"),
                    1,
                    4,
                    sid[0],
                    sid[1],
                    sid[2],
                    sid[3],
                ];
                stream
                    .write_all(&resp)
                    .await
                    .map_err(|e| format!("response headers: {e}"))?;
                stream
                    .write_all(hpack)
                    .await
                    .map_err(|e| format!("response hpack: {e}"))?;
                if let Some(tx) = headers_sent.take() {
                    let _ = tx.send(());
                }
            }
            (3, _) if ping_stream == Some(sid) => {
                if let Some(tx) = cancelled.take() {
                    let _ = tx.send(tokio::time::Instant::now());
                }
            }
            (7, _) if cancelled.is_some() => {
                return Err("client sent GOAWAY before cancelling stream".into());
            }
            _ => {}
        }
    }
    std::future::pending::<()>().await;
    Ok(())
}

#[tokio::test]
async fn a_stalled_named_ping_times_out_and_allows_the_next_lookup() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let stalled_addr = listener.local_addr().expect("bound");
    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let (b, b_table, _) = serving_member("B", Vec::new()).await;
    let (membership_tx, mut membership_rx) = watch::channel(0u64);
    let mut b = b
        .with_membership_watch(Arc::new(membership_tx))
        .with_init_peer_names(vec!["smg:39527".into()]);
    let lookups = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&lookups);
    let (started_tx, started_rx) = oneshot::channel();
    let started = parking_lot::Mutex::new(Some(started_tx));
    b.look_up = Box::new(move |_| {
        let nth = count.fetch_add(1, Ordering::Relaxed);
        if nth == 0 {
            if let Some(tx) = started.lock().take() {
                let _ = tx.send(tokio::time::Instant::now());
            }
            Box::pin(std::future::ready(Ok(vec![stalled_addr])))
        } else {
            Box::pin(std::future::ready(Ok(vec![a_addr])))
        }
    });
    let sought = Arc::clone(&b.peers_sought);
    let (headers_tx, headers_rx) = oneshot::channel();
    let (cancelled_tx, cancelled_rx) = oneshot::channel();
    run_beside(b, async {
        tokio::select! {
            ended = serve_headers_then_stall(listener, headers_tx, cancelled_tx) => {
                panic!("stalled peer stopped unexpectedly: {ended:?}");
            }
            () = async {
                let first_started = tokio::time::timeout(Duration::from_secs(5), started_rx)
                    .await
                    .expect("first lookup ran")
                    .expect("started instant");
                let deadline = first_started + super::PING_TIMEOUT;
                let cancel_slack = Duration::from_secs(2);
                let cancel_deadline = deadline + cancel_slack;
                let retry_deadline = deadline + Duration::from_secs(5);
                tokio::time::timeout_at(cancel_deadline, headers_rx)
                    .await
                    .expect("the stalled peer sent response headers")
                    .expect("headers signal");
                let before_timeout = deadline - Duration::from_millis(500);
                let notified = tokio::time::timeout_at(before_timeout, membership_rx.changed())
                    .await
                    .is_ok();
                let sought_now = sought.load(Ordering::Acquire);
                let lookups_now = lookups.load(Ordering::Relaxed);
                if tokio::time::Instant::now() < deadline {
                    assert!(!notified, "first attempt notified before PING_TIMEOUT");
                    assert!(!sought_now, "sought before PING_TIMEOUT");
                    assert_eq!(lookups_now, 1, "retried before PING_TIMEOUT");
                }
                let cancelled_at = tokio::time::timeout_at(cancel_deadline, cancelled_rx)
                    .await
                    .expect("the stalled ping cancelled within PING_TIMEOUT plus slack")
                    .expect("cancel instant");
                let elapsed = cancelled_at.saturating_duration_since(first_started);
                assert!(
                    elapsed >= super::PING_TIMEOUT && elapsed <= super::PING_TIMEOUT + cancel_slack,
                    "cancelled after {elapsed:?}, expected {:?}..={:?}",
                    super::PING_TIMEOUT,
                    super::PING_TIMEOUT + cancel_slack
                );
                tokio::time::timeout_at(retry_deadline, async {
                    while !b_table.read().contains_key("A") {
                        membership_rx.changed().await.expect("watch stays open");
                    }
                })
                .await
                .expect("next lookup joined A before the retry deadline");
            } => {}
        }
    })
    .await;
}

#[tokio::test]
async fn the_last_name_finishing_during_a_literal_retry_sets_peers_sought_once() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let literal_addr = listener.local_addr().expect("bound");
    let (mut b, _, _) = serving_member("B", vec![literal_addr]).await;
    let (membership_tx, mut membership_rx) = watch::channel(0u64);
    b = b
        .with_membership_watch(Arc::new(membership_tx))
        .with_init_peer_names(vec!["slow:39527".into()]);
    let (release_tx, release_rx) = oneshot::channel::<()>();
    let release = parking_lot::Mutex::new(Some(release_rx));
    b.look_up = Box::new(move |_| {
        let wait = release.lock().take();
        Box::pin(async move {
            if let Some(wait) = wait {
                let _ = wait.await;
            }
            Err(anyhow::anyhow!("no such name"))
        })
    });
    let sought = Arc::clone(&b.peers_sought);
    let (stop, signal) = watch::channel(false);
    let scenario = async {
        let (first, _) = tokio::time::timeout(Duration::from_secs(5), listener.accept())
            .await
            .expect("the literal peer's first dial")
            .expect("accept first dial");
        drop(first);
        let retry = tokio::time::timeout(Duration::from_secs(5), listener.accept())
            .await
            .expect("the literal peer's retry dial")
            .expect("accept retry dial");
        assert!(!sought.load(Ordering::Acquire), "the name has not ended");
        assert_eq!(*membership_rx.borrow(), 0);
        release_tx.send(()).expect("release the name lookup");
        tokio::time::timeout(Duration::from_secs(2), membership_rx.changed())
            .await
            .expect("peers_sought notified while the retry is still blocked")
            .expect("watch stays open");
        assert!(sought.load(Ordering::Acquire));
        assert_eq!(*membership_rx.borrow(), 1);
        stop.send(true).expect("the loop listens");
        drop(retry);
        drop(listener);
    };
    let (ended, ()) = tokio::join!(b.event_loop(signal), scenario);
    ended.expect("a clean stop");
    assert_eq!(*membership_rx.borrow(), 1, "notified only once");

    let silent = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let silent_addr = silent.local_addr().expect("bound");
    let (mut c, _, _) = serving_member("C", vec![silent_addr]).await;
    let (c_tx, mut c_rx) = watch::channel(0u64);
    c = c
        .with_membership_watch(Arc::new(c_tx))
        .with_init_peer_names(vec!["fast:39527".into()]);
    let calls = AtomicUsize::new(0);
    let (second_tx, second_rx) = oneshot::channel::<()>();
    let second = parking_lot::Mutex::new(Some(second_tx));
    c.look_up = Box::new(move |_| {
        if calls.fetch_add(1, Ordering::Relaxed) == 1 {
            if let Some(tx) = second.lock().take() {
                let _ = tx.send(());
            }
        }
        Box::pin(std::future::ready(Err(anyhow::anyhow!("no such name"))))
    });
    let c_sought = Arc::clone(&c.peers_sought);
    run_beside(c, async {
        let first_dial = tokio::time::timeout(Duration::from_secs(5), silent.accept())
            .await
            .expect("the literal peer's first dial")
            .expect("accept first dial");
        tokio::time::timeout(Duration::from_secs(5), second_rx)
            .await
            .expect("the name finished its first attempt and started its retry")
            .expect("second lookup signal");
        assert!(
            !c_sought.load(Ordering::Acquire),
            "literal peer's first dial has not ended"
        );
        assert_eq!(*c_rx.borrow(), 0);
        drop(first_dial);
        drop(silent);
        tokio::time::timeout(Duration::from_secs(5), c_rx.changed())
            .await
            .expect("peers_sought notified after the first dial ended")
            .expect("watch stays open");
        assert!(c_sought.load(Ordering::Acquire));
        assert_eq!(*c_rx.borrow(), 1);
    })
    .await;
}

#[tokio::test]
async fn a_stop_drops_an_in_flight_lookup_while_a_round_still_dials() {
    let silent = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let silent_addr = silent.local_addr().expect("bound");
    let (b, _, _) = serving_member("B", vec![silent_addr]).await;
    let mut b = b.with_init_peer_names(vec!["smg:39527".into()]);
    let (started_tx, started_rx) = oneshot::channel();
    let (dropped_tx, dropped_rx) = oneshot::channel::<()>();
    let gate = parking_lot::Mutex::new(Some((started_tx, dropped_tx)));
    b.look_up = Box::new(move |_| {
        let pair = gate.lock().take();
        Box::pin(async move {
            let Some((started_tx, _drop_guard)) = pair else {
                return Ok(Vec::new());
            };
            let _ = started_tx.send(());
            std::future::pending().await
        })
    });
    let (stop, signal) = watch::channel(false);
    let scenario = async {
        started_rx.await.expect("the lookup started");
        let round_dial = silent.accept().await.expect("the round's dial");
        stop.send(true).expect("the loop listens");
        tokio::time::timeout(Duration::from_secs(1), dropped_rx)
            .await
            .expect("the in-flight lookup is dropped at the stop")
            .expect_err("the drop guard closed its sender");
        drop(round_dial);
        drop(silent);
    };
    let (ended, ()) = tokio::time::timeout(Duration::from_secs(10), async {
        tokio::join!(b.event_loop(signal), scenario)
    })
    .await
    .expect("the loop stopped after the round's dial ended");
    ended.expect("a clean stop");
}

#[tokio::test]
async fn a_failed_join_dial_skips_ping_req_through_live_members() {
    use crate::tests::test_utils::bind_node;

    let dead = non_listening_socket();
    let dead_addr = dead.local_addr().expect("dead join peer");
    let (relay_listener, relay_addr) = bind_node().await;
    let b_addr = SocketAddr::from(([127, 0, 0, 1], 9));
    let table = Arc::new(RwLock::new(BTreeMap::from([
        (
            "B".to_string(),
            NodeState {
                address: b_addr.to_string(),
                ..node("B")
            },
        ),
        (
            "C".to_string(),
            NodeState {
                address: relay_addr.to_string(),
                ..node("C")
            },
        ),
    ])));
    let b = GossipController::new(
        table,
        b_addr,
        "B",
        vec![dead_addr],
        Dialer::new(None),
        Arc::default(),
    );
    let join = round_peer(&b, 0, &mut JoinState::new(1), &HashMap::new()).expect("the join peer");
    let dial = b.connect_to_peer(&join);
    tokio::pin!(dial);
    let (result, relayed) = tokio::select! {
        result = &mut dial => (result, false),
        accepted = relay_listener.accept() => {
            drop(accepted.expect("relay connection"));
            (dial.await, true)
        }
    };
    assert!(
        !relayed,
        "failed join dial relayed PingReq to live member C"
    );
    let err = result.expect_err("dial to non-listening join peer must fail");
    let msg = err.to_string();
    let expected = format!("Failed to dial join peer init_peer at {dead_addr}: ");
    assert!(msg.starts_with(&expected), "{msg}");
    assert!(!msg.contains("ping-req"), "{msg}");
}

/// C, B's only live member and its join peer, is gone: B's first round probes
/// it as a member. A join peer that B does not hold costs the verdict one round.
#[tokio::test]
async fn a_join_peer_held_as_a_live_member_is_probed_as_that_member() {
    let (gone, elsewhere) = (non_listening_socket(), non_listening_socket());
    let c_addr = gone.local_addr().expect("C's address");
    let other = elsewhere.local_addr().expect("a join peer B does not hold");
    let b_addr = SocketAddr::from(([127, 0, 0, 1], 9));
    let member = |name: &str, address: SocketAddr| {
        let address = address.to_string();
        (
            name.to_string(),
            NodeState {
                address,
                ..node(name)
            },
        )
    };
    let mut rounds = Vec::new();
    for join_peers in [vec![c_addr], vec![other, c_addr]] {
        let table = BTreeMap::from([member("B", b_addr), member("C", c_addr)]);
        let table = Arc::new(RwLock::new(table));
        let mut join = JoinState::new(join_peers.len());
        let dialer = Dialer::new(None);
        let b = GossipController::new(
            Arc::clone(&table),
            b_addr,
            "B",
            join_peers,
            dialer,
            Arc::default(),
        );
        let mut retries = HashMap::new();
        let mut round = 0;
        while table.read()["C"].status != NodeStatus::Suspected as i32 {
            assert!(round < 4, "B still holds C live after {round} rounds");
            let peer = round_peer(&b, round, &mut join, &retries);
            let peer = peer.expect("a peer to dial");
            let outcome = GossipController::dial_with_backoff(
                &mut retries,
                &peer.key,
                || b.connect_to_peer(&peer),
                || b.has_another_member(),
            )
            .await;
            b.seek(&mut join, &peer, &outcome);
            round += 1;
        }
        rounds.push(round);
    }
    assert_eq!(rounds, [1, 2], "B's rounds until it holds C Suspected");
}

#[test]
fn a_member_that_answers_at_a_join_entry_and_advertises_elsewhere_is_not_dialed_as_a_join_peer() {
    use super::NodeUpdate;

    let (b, table, _) = controller_with_peer(at("C", 3));
    let mut join = join_state(&[0]);
    let no_retries = HashMap::new();
    let first = round_peer(&b, 0, &mut join, &no_retries).expect("C");
    let moved = NodeUpdate {
        name: "C".into(),
        address: "127.0.0.1:7".into(),
        status: NodeStatus::Alive as i32,
    };
    let probe = first.probe(&table.read(), "self");
    GossipController::record_in_table(&table, "self", &probe, &moved).expect("C's answer");
    assert_eq!(table.read()["C"].address, moved.address);
    b.seek(&mut join, &first, &DialOutcome::Connected { live: true });
    let next = round_peer(&b, 1, &mut join, &no_retries).expect("a peer");
    assert_eq!([first.node.name, next.node.name], ["C", "C"], "B's dials");
}

#[test]
fn a_join_entry_whose_member_goes_down_is_not_dialed_in_another_members_place() {
    use super::{write_member, Write};

    let (b, table, _) = controller_with_peer(at("L", 3));
    table.write().insert("M".into(), at("M", 7));
    let mut join = join_state(&[0]);
    let no_retries = HashMap::new();
    let first = round_peer(&b, 0, &mut join, &no_retries).expect("a member");
    assert!(matches!(first.key, PeerKey::Member(_)), "{:?}", first.key);
    let down = NodeState {
        status: NodeStatus::Down as i32,
        version: 2,
        ..at("L", 3)
    };
    write_member(&mut table.write(), "self", Write::Peer(down)).expect("the verdict on L");
    let next = round_peer(&b, 1, &mut join, &no_retries).expect("a peer");
    assert_eq!(next.node.name, "M", "B's dial after L is Down");
}

#[test]
fn a_join_entry_whose_member_is_checked_at_a_ready_pod_is_not_dialed_in_its_place() {
    let (b, table, _) = controller_with_peer(at("C", 3));
    ready_pod(&table, "C", "127.0.0.1:4");
    let mut join = JoinState::new(2);
    let first = round_peer(&b, 0, &mut join, &HashMap::new()).expect("a peer");
    let dialed = (first.node.name.as_str(), first.node.address.as_str());
    assert_eq!(dialed, ("C", "127.0.0.1:4"), "B's first dial");
    assert!(join.unprobed.is_empty(), "{:?}", join.unprobed);
}

#[test]
fn a_join_entry_a_restart_probe_reached_is_not_dialed_in_a_members_place() {
    let gone = NodeState {
        status: NodeStatus::Down as i32,
        ..at("gone", 3)
    };
    let (b, table, _) = controller_with_peer(gone.clone());
    let restart = BTreeMap::from([(gone.name.clone(), gone)]);
    let mut join = join_state(&[0]);
    let no_retries = HashMap::new();
    let first = b
        .peer_to_dial(&restart, 1, &mut join, &no_retries)
        .expect("the restart");
    b.seek(&mut join, &first, &DialOutcome::Connected { live: true });
    table.write().insert("N".to_string(), at("N", 7));
    let next = round_peer(&b, 2, &mut join, &no_retries).expect("a peer");
    assert_eq!(
        [first.node.name, next.node.name],
        ["gone", "N"],
        "B's dials"
    );
}

#[test]
fn a_join_peer_typed_with_a_flow_label_is_the_socket_its_text_names() {
    use std::net::{Ipv6Addr, SocketAddrV6};

    let seed = SocketAddrV6::new(Ipv6Addr::LOCALHOST, 9, 7, 3);
    let table = Arc::new(RwLock::new(BTreeMap::from([("N".to_string(), at("N", 7))])));
    let b = GossipController::new(
        Arc::clone(&table),
        "127.0.0.1:1".parse().unwrap(),
        "self",
        vec![seed.into()],
        Dialer::new(None),
        Arc::default(),
    );
    let mut join_state_b = JoinState::new(1);
    let no_retries = HashMap::new();
    let join = round_peer(&b, 0, &mut join_state_b, &no_retries).expect("the join peer");
    assert_eq!(join.node.address, "[::1%3]:9");
    b.seek(
        &mut join_state_b,
        &join,
        &DialOutcome::Connected { live: true },
    );
    let next = round_peer(&b, 1, &mut join_state_b, &no_retries).expect("a peer");

    let held = NodeState {
        address: join.node.address,
        ..node("L")
    };
    *table.write() = BTreeMap::from([(held.name.clone(), held)]);
    let member = round_peer(&b, 0, &mut JoinState::new(1), &no_retries).expect("a peer");
    assert_eq!(
        [join.node.name, next.node.name, member.node.name],
        ["init_peer", "N", "L"],
        "B's dials: the join peer, then N; and L where B holds it at the join peer"
    );
}

/// One write of another thread moves the table between two states. A round reads one of them:
/// the join entry is out of `unprobed` exactly when the member at its socket is a target.
#[test]
fn a_round_reads_its_targets_and_its_join_entries_from_one_table() {
    use NodeStatus::{Alive, Down};

    let (b, table, _) = controller_with_peer(at("C", 7));
    let stop = AtomicBool::new(false);
    let mixed = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !stop.load(Ordering::Relaxed) {
                for (a, c) in [(Some(at("A", 3)), Down), (None, Alive)] {
                    let mut table = table.write();
                    table.get_mut("C").expect("C").status = c as i32;
                    match a {
                        Some(a) => table.insert("A".into(), a),
                        None => table.remove("A"),
                    };
                }
            }
        });
        let mixed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (0..20_000).find_map(|_| {
                let mut join = join_state(&[0]);
                let targets = b.round_targets(&mut join);
                let names: Vec<_> = targets.keys().cloned().collect();
                (join.unprobed.is_empty() != targets.contains_key("A")
                    || join.unjoined.is_empty() != targets.contains_key("A"))
                .then_some((names, join.unprobed, join.unjoined))
            })
        }));
        stop.store(true, Ordering::Relaxed);
        mixed.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    });
    assert_eq!(
        mixed, None,
        "a round's targets, beside its join entries left to seek"
    );
}

#[test]
fn a_node_named_for_the_first_join_peer_still_records_its_reply() {
    use super::NodeUpdate;

    let own = node(INIT_PEER_NAME);
    let state = Arc::new(RwLock::new(BTreeMap::from([(
        own.name.clone(),
        own.clone(),
    )])));
    let controller = GossipController::new(
        Arc::clone(&state),
        own.address.parse().expect("own socket"),
        &own.name,
        vec![SocketAddr::from(([127, 0, 0, 1], 2))],
        Dialer::new(None),
        Arc::default(),
    );
    let seed = controller
        .peer_to_dial(
            &controller.probe_targets(),
            0,
            &mut JoinState::new(1),
            &HashMap::new(),
        )
        .expect("join peer");
    assert_eq!(seed.node.name, own.name);
    let probe = seed.probe(&state.read(), &own.name);
    let reply = NodeUpdate {
        name: "member".into(),
        address: seed.node.address.clone(),
        status: NodeStatus::Alive as i32,
    };
    GossipController::record_in_table(&state, &own.name, &probe, &reply).expect("join reply");
    assert_eq!(state.read()[&own.name], own);
    assert_eq!(state.read()["member"].address, reply.address);
    assert!(controller.has_another_member());
}

#[test]
fn a_join_probe_checks_the_leave_under_the_answering_name() {
    use NodeStatus::{Alive, Leaving};

    use super::{write_member, NodeUpdate, Write};

    for (round, name, newer_leave, status, expected) in [
        (0, "init_peer", false, Alive, (Alive, 3)),
        (1, "init_peer_1", false, Alive, (Alive, 3)),
        (0, "member", false, Alive, (Alive, 3)),
        (0, "init_peer", true, Alive, (Leaving, 4)),
        (1, "member", true, Alive, (Leaving, 4)),
        (0, "init_peer", false, Leaving, (Leaving, 2)),
        (1, "init_peer_1", false, NodeStatus::Suspected, (Leaving, 2)),
    ] {
        for relayed in [false, true] {
            let leave = NodeState {
                status: Leaving as i32,
                version: 2,
                ..node(name)
            };
            let (controller, state, own) = controller_with_peer(leave.clone());
            let mut join = join_at(usize::try_from(round).expect("join index"));
            let seed = controller
                .peer_to_dial(
                    &controller.probe_targets(),
                    round,
                    &mut join,
                    &HashMap::new(),
                )
                .expect("configured join peer");
            let probe = seed.probe(&state.read(), &own.name);
            if newer_leave {
                let next = NodeState {
                    version: 4,
                    ..leave
                };
                write_member(&mut state.write(), "self", Write::Peer(next));
            }
            let answer = NodeUpdate {
                name: name.into(),
                address: seed.node.address.clone(),
                status: status as i32,
            };
            if relayed {
                assert!(GossipController::record_relayed_answer(
                    &state, "self", &probe, "relay", &answer,
                ));
            } else {
                let recorded = GossipController::record_in_table(&state, "self", &probe, &answer);
                assert_eq!(
                    recorded.is_some(),
                    expected.0 == Alive,
                    "{name}, {status:?}"
                );
            }
            let table = state.read();
            let held = &table[name];
            assert_eq!(
                (held.status(), held.version),
                expected,
                "{name} at {round}, relayed={relayed}"
            );
            if expected.0 == Alive {
                assert_eq!(held.address, answer.address);
            }
            assert_eq!(table.len(), 2);
            assert_eq!(table["self"], own);
        }
    }
}

/// A node has sought its peers once a dial to every join peer's socket has
/// ended, answered or refused, or once its table holds a member to probe;
/// a dial still in backoff ends nothing, and with no join peer the node
/// has sought them from the start.
#[test]
fn a_node_has_sought_its_peers_once_its_join_peers_are_dialled_or_a_member_is_known() {
    let answered = || DialOutcome::JoinPeerAlone {
        next_delay: Duration::from_secs(1),
    };
    let refused = || DialOutcome::Failed {
        error: anyhow::anyhow!("refused"),
        attempt: 1,
        next_delay: Duration::from_secs(1),
    };
    let waiting = || DialOutcome::BackingOff {
        next_delay: Duration::from_secs(1),
    };
    // A dial: its key, its loopback port and its end. Join peer `i` is at port `i + 1`.
    type Dial = (PeerKey, u16, fn() -> DialOutcome);
    type Case<'a> = (&'a str, usize, &'a [&'a str], &'a [Dial], [bool; 2]);
    let cases: [Case<'_>; 7] = [
        (
            "answered",
            1,
            &[],
            &[
                (PeerKey::Join(0), 1, answered),
                (PeerKey::Join(0), 1, answered),
            ],
            [true; 2],
        ),
        (
            "refused",
            1,
            &[],
            &[
                (PeerKey::Join(0), 1, refused),
                (PeerKey::Join(0), 1, refused),
            ],
            [true; 2],
        ),
        (
            "the first of two answered",
            2,
            &[],
            &[
                (PeerKey::Join(0), 1, answered),
                (PeerKey::Join(1), 2, waiting),
            ],
            [false; 2],
        ),
        (
            "the second of two refused",
            2,
            &[],
            &[
                (PeerKey::Join(0), 1, answered),
                (PeerKey::Join(1), 2, refused),
            ],
            [false, true],
        ),
        (
            "a restart shares the join peer's log name, at another socket",
            1,
            &[],
            &[
                (PeerKey::Member("init_peer".into()), 7, refused),
                (PeerKey::Join(0), 1, answered),
            ],
            [false, true],
        ),
        (
            "a restart probe at the join peer's socket",
            1,
            &[],
            &[
                (PeerKey::Member("gone".into()), 1, waiting),
                (PeerKey::Member("gone".into()), 1, refused),
            ],
            [false, true],
        ),
        (
            "a member in the table",
            2,
            &["peer-a"],
            &[
                (PeerKey::Member("peer-a".into()), 1, answered),
                (PeerKey::Member("peer-a".into()), 1, waiting),
            ],
            [true; 2],
        ),
    ];
    for (case, join_peers, members, dials, sought) in cases {
        let table = members.iter().map(|name| (name.to_string(), node(name)));
        let seeds = (1..)
            .take(join_peers)
            .map(|port: u16| SocketAddr::from(([127, 0, 0, 1], port)));
        let flag = Arc::new(AtomicBool::new(false));
        let controller = GossipController::new(
            Arc::new(RwLock::new(table.collect())),
            "127.0.0.1:9".parse().unwrap(),
            "self",
            seeds.collect(),
            Dialer::new(None),
            Arc::clone(&flag),
        );
        let mut join = JoinState::new(join_peers);
        let after: Vec<bool> = dials
            .iter()
            .map(|(key, port, outcome)| {
                let peer = DialTarget {
                    key: key.clone(),
                    node: at("dialed", *port),
                };
                controller.seek(&mut join, &peer, &outcome());
                flag.load(Ordering::Acquire)
            })
            .collect();
        assert_eq!(after, sought, "{case}");
    }

    let alone = crate::MeshServerBuilder::new(
        "self".to_string(),
        "127.0.0.1:9".parse().unwrap(),
        "127.0.0.1:9".parse().unwrap(),
        Vec::new(),
    );
    assert!(alone.build().1.peers_sought(), "no join peer");
    let joining = crate::MeshServerBuilder::new(
        "self".to_string(),
        "127.0.0.1:9".parse().unwrap(),
        "127.0.0.1:9".parse().unwrap(),
        vec!["127.0.0.1:1".parse().unwrap()],
    );
    assert!(!joining.build().1.peers_sought(), "a join peer not dialled");
}

#[test]
fn bootstrap_fleet_size_deduplicates_self_duplicates_and_peer_names() {
    use std::{
        net::{Ipv6Addr, SocketAddrV6},
        num::NonZeroU32,
    };

    use crate::MeshServerBuilder;

    let bind: SocketAddr = "0.0.0.0:39527".parse().unwrap();
    let adv: SocketAddr = "10.0.0.1:39527".parse().unwrap();
    let alone = MeshServerBuilder::new("gw-1".into(), bind, adv, Vec::new()).build();
    assert_eq!(alone.1.bootstrap_fleet_size(), None);

    let self_only = MeshServerBuilder::new(
        "gw-1".into(),
        bind,
        adv,
        vec![
            adv,
            bind,
            "127.0.0.1:39527".parse().unwrap(),
            "[::ffff:10.0.0.1]:39527".parse().unwrap(),
        ],
    )
    .build();
    assert_eq!(self_only.1.bootstrap_fleet_size(), None);

    let v4_keeps_v6_loopback =
        MeshServerBuilder::new("gw".into(), bind, adv, vec!["[::1]:39527".parse().unwrap()])
            .build();
    assert_eq!(
        v4_keeps_v6_loopback
            .1
            .bootstrap_fleet_size()
            .map(NonZeroU32::get),
        Some(2),
        "IPv4-only 0.0.0.0 bind does not serve [::1]"
    );

    let v6_bind: SocketAddr = "[::]:39527".parse().unwrap();
    let v6_ip: Ipv6Addr = "2001:db8::1".parse().unwrap();
    let v6_adv = SocketAddr::V6(SocketAddrV6::new(v6_ip, 39527, 7, 0));
    let v6_self_only = MeshServerBuilder::new(
        "gw".into(),
        v6_bind,
        v6_adv,
        vec![v6_adv, "[::1]:39527".parse().unwrap()],
    )
    .build();
    assert_eq!(
        v6_self_only.1.bootstrap_fleet_size(),
        None,
        "IPv6 adv flowinfo is cleared before self comparison and [::1] matches [::]"
    );

    let v6_keeps_v4_loopback = MeshServerBuilder::new(
        "gw".into(),
        v6_bind,
        v6_adv,
        vec!["127.0.0.1:39527".parse().unwrap()],
    )
    .build();
    assert_eq!(
        v6_keeps_v4_loopback
            .1
            .bootstrap_fleet_size()
            .map(NonZeroU32::get),
        Some(2),
        "IPv6 [::] bind keeps IPv4 loopback peer"
    );

    let mixed = MeshServerBuilder::new(
        "gw".into(),
        bind,
        adv,
        vec![
            adv,
            "10.0.0.2:39527".parse().unwrap(),
            "10.0.0.2:39527".parse().unwrap(),
            "[::ffff:10.0.0.2]:39527".parse().unwrap(),
        ],
    )
    .with_init_peer_names(vec![
        "gw.east:39527".into(),
        "GW.EAST.:39527".into(),
        "gw.west:39527".into(),
        "gw:39527".into(),
        "10.0.0.2:39527".into(),
    ])
    .build();
    assert_eq!(
        mixed.1.bootstrap_fleet_size().map(NonZeroU32::get),
        Some(5),
        "self + 10.0.0.2 + gw.east + gw.west + gw"
    );
}

#[tokio::test]
async fn a_stalled_literal_join_ping_times_out_and_sets_all_peers_sought() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let stalled_addr = listener.local_addr().expect("bound");
    let (_, _, a_addr) = serving_member("A", Vec::new()).await;
    let (b, _, _) = serving_member("B", vec![a_addr, stalled_addr]).await;
    let all_sought = Arc::new(AtomicBool::new(false));
    let (membership_tx, mut membership_rx) = watch::channel(0u64);
    let b = b
        .with_all_peers_sought(Arc::clone(&all_sought))
        .with_membership_watch(Arc::new(membership_tx));
    let sought = Arc::clone(&b.peers_sought);
    let (headers_tx, headers_rx) = oneshot::channel();
    let (cancelled_tx, cancelled_rx) = oneshot::channel();
    run_beside(b, async {
        tokio::select! {
            ended = serve_headers_then_stall(listener, headers_tx, cancelled_tx) => {
                panic!("stalled peer stopped unexpectedly: {ended:?}");
            }
            () = async {
                tokio::time::timeout(Duration::from_secs(5), async {
                    while !sought.load(Ordering::Acquire) {
                        membership_rx.changed().await.expect("watch open");
                    }
                })
                .await
                .expect("B joined A");
                assert!(!all_sought.load(Ordering::Acquire));

                tokio::time::timeout(Duration::from_secs(5), headers_rx)
                    .await
                    .expect("stalled join peer sent headers")
                    .expect("headers signal");
                let cancel_deadline = tokio::time::Instant::now()
                    + super::PING_TIMEOUT
                    + Duration::from_secs(2);
                tokio::time::timeout_at(cancel_deadline, cancelled_rx)
                    .await
                    .expect("stalled literal join ping cancelled within PING_TIMEOUT")
                    .expect("cancel signal");
                tokio::time::timeout(Duration::from_secs(2), async {
                    while !all_sought.load(Ordering::Acquire) {
                        membership_rx.changed().await.expect("watch open");
                    }
                })
                .await
                .expect("all_peers_sought set after stalled join peer timed out");
            } => {}
        }
    })
    .await;
}

#[tokio::test]
async fn a_stalled_restart_probe_during_initial_sweep_times_out_and_sets_all_peers_sought() {
    use crate::membership::{write_member, Write, DISCOVERED};

    let dead = non_listening_socket();
    let dead_addr = dead.local_addr().expect("dead join peer");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let stalled_addr = listener.local_addr().expect("bound");
    let (b, b_table, _) = serving_member("B", vec![dead_addr, stalled_addr]).await;
    let d_down = NodeState {
        name: "D".into(),
        address: stalled_addr.to_string(),
        status: NodeStatus::Down as i32,
        version: 2,
        metadata: HashMap::from([(DISCOVERED.into(), Vec::new())]),
    };
    let d_stale_alive = NodeState {
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::new(),
        ..d_down.clone()
    };
    {
        let mut table = b_table.write();
        table.insert("D".into(), d_down);
        write_member(&mut table, "B", Write::Peer(d_stale_alive));
    }
    assert!(
        super::restart_targets(&b_table.read(), "B")
            .next()
            .is_some(),
        "D must be a non-live restart target"
    );
    let all_sought = Arc::new(AtomicBool::new(false));
    let (membership_tx, mut membership_rx) = watch::channel(0u64);
    let b = b
        .with_all_peers_sought(Arc::clone(&all_sought))
        .with_membership_watch(Arc::new(membership_tx));
    let sought = Arc::clone(&b.peers_sought);
    let (headers_tx, headers_rx) = oneshot::channel();
    let (cancelled_tx, cancelled_rx) = oneshot::channel();
    run_beside(b, async {
        tokio::select! {
            ended = serve_headers_then_stall(listener, headers_tx, cancelled_tx) => {
                panic!("stalled peer stopped unexpectedly: {ended:?}");
            }
            () = async {
                tokio::time::timeout(Duration::from_secs(5), headers_rx)
                    .await
                    .expect("stalled restart target sent headers on odd round")
                    .expect("headers signal");
                assert!(!all_sought.load(Ordering::Acquire));
                let cancel_deadline = tokio::time::Instant::now()
                    + super::PING_TIMEOUT
                    + Duration::from_secs(2);
                tokio::time::timeout_at(cancel_deadline, cancelled_rx)
                    .await
                    .expect("stalled restart probe cancelled within PING_TIMEOUT")
                    .expect("cancel signal");
                tokio::time::timeout(Duration::from_secs(2), async {
                    while !all_sought.load(Ordering::Acquire) {
                        membership_rx.changed().await.expect("watch open");
                    }
                })
                .await
                .expect("all_peers_sought set after stalled restart probe timed out");
                assert!(sought.load(Ordering::Acquire));
                assert!(
                    super::restart_targets(&b_table.read(), "B")
                        .next()
                        .is_none(),
                    "timed-out restart hint must be retired"
                );
            } => {}
        }
    })
    .await;
}

#[tokio::test]
async fn a_stalled_join_retry_after_the_initial_sweep_still_times_out() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let stalled_addr = listener.local_addr().expect("bound");
    let (b, _, _) = serving_member("B", vec![stalled_addr]).await;
    let no_retries = HashMap::new();
    let join = round_peer(&b, 0, &mut JoinState::new(1), &no_retries).expect("B's join peer");
    assert!(matches!(join.key, PeerKey::Join(_)));
    b.literals_sought.store(true, Ordering::SeqCst);

    let (headers_tx, headers_rx) = oneshot::channel();
    let (cancelled_tx, cancelled_rx) = oneshot::channel();
    tokio::select! {
        ended = serve_headers_then_stall(listener, headers_tx, cancelled_tx) => {
            panic!("stalled peer stopped unexpectedly: {ended:?}");
        }
        () = async {
            let err = tokio::time::timeout(
                super::PING_TIMEOUT + Duration::from_secs(2),
                b.connect_to_peer(&join),
            )
            .await
            .expect("stalled join retry timed out within PING_TIMEOUT")
            .expect_err("stalled join retry must return Err");
            assert!(
                err.to_string().contains("no answer within"),
                "expected deadline timeout error, got: {err}"
            );
            tokio::time::timeout(Duration::from_secs(2), headers_rx)
                .await
                .expect("stalled peer sent headers before timeout")
                .expect("headers signal");
            tokio::time::timeout(Duration::from_secs(2), cancelled_rx)
                .await
                .expect("stalled join stream cancelled within slack")
                .expect("cancel signal");
        } => {}
    }
}

#[tokio::test]
async fn unconfirmed_discovery_does_not_retire_join_peer_in_round_targets_or_introduce() {
    use crate::{is_discovered, membership::DISCOVERED};

    let (_, _, d_addr) = serving_member("D", Vec::new()).await;
    let a_addr: SocketAddr = "127.0.0.1:10001".parse().unwrap();
    let mut d_discovered = NodeState {
        name: "D".into(),
        address: d_addr.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::new(),
    };
    d_discovered.metadata.insert(DISCOVERED.into(), Vec::new());

    let (b, b_table, _) = serving_member("B", vec![a_addr, d_addr]).await;
    {
        let mut table = b_table.write();
        table.insert("A".into(), at("A", a_addr.port()));
        table.insert("D".into(), d_discovered);
    }

    let mut join = JoinState::new(2);
    let _targets = b.round_targets(&mut join);
    assert_eq!(
        join.unprobed,
        HashSet::from([1]),
        "unconfirmed discovered pod must stay unprobed"
    );
    assert_eq!(
        join.unjoined,
        HashSet::from([1]),
        "unconfirmed discovered pod must stay unjoined"
    );

    b.introduce("d:39527", d_addr).await;
    assert!(
        !is_discovered(&b_table.read()["D"]),
        "introduce must probe and confirm a discovered entry instead of skipping it"
    );
}

#[test]
fn all_peers_sought_waits_for_every_join_peer_after_a_live_member_joins() {
    let table = BTreeMap::from([("peer-a".to_string(), node("peer-a"))]);
    let seeds = vec![
        SocketAddr::from(([127, 0, 0, 1], 1)),
        SocketAddr::from(([127, 0, 0, 1], 2)),
    ];
    let sought = Arc::new(AtomicBool::new(false));
    let all_sought = Arc::new(AtomicBool::new(false));
    let (membership_tx, membership_rx) = watch::channel(0u64);
    let controller = GossipController::new(
        Arc::new(RwLock::new(table)),
        "127.0.0.1:9".parse().unwrap(),
        "self",
        seeds,
        Dialer::new(None),
        Arc::clone(&sought),
    )
    .with_all_peers_sought(Arc::clone(&all_sought))
    .with_membership_watch(Arc::new(membership_tx));
    let mut join = JoinState::new(2);
    let refused = DialOutcome::Failed {
        error: anyhow::anyhow!("refused"),
        attempt: 1,
        next_delay: Duration::from_secs(1),
    };

    let first = DialTarget {
        key: PeerKey::Join(0),
        node: at("dialed", 1),
    };
    controller.seek(&mut join, &first, &DialOutcome::Connected { live: true });
    assert!(sought.load(Ordering::Acquire));
    assert!(!all_sought.load(Ordering::Acquire));
    let version_after_first = *membership_rx.borrow();
    assert!(version_after_first > 0);

    let second = DialTarget {
        key: PeerKey::Join(1),
        node: at("dialed", 2),
    };
    controller.seek(&mut join, &second, &refused);
    assert!(all_sought.load(Ordering::Acquire));
    assert!(*membership_rx.borrow() > version_after_first);
}

#[tokio::test]
async fn repeated_failures_lengthen_the_wait_per_peer() {
    let mut retry_managers = HashMap::new();
    let peer_a = PeerKey::Member("peer-a".into());
    let peer_b = PeerKey::Member("peer-b".into());
    let calls = Arc::new(AtomicUsize::new(0));

    GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer_a,
        connect(&calls, false),
        || true,
    )
    .await;
    retry_managers
        .get_mut(&peer_a)
        .expect("member retry")
        .last_attempt = Some(Instant::now() - Duration::from_secs(5));
    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer_a,
        connect(&calls, false),
        || true,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Failed { attempt: 2, next_delay, .. } if next_delay == Duration::from_secs(2)),
        "{outcome:?}"
    );

    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer_b,
        connect(&calls, true),
        || true,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Connected { live: true }),
        "{outcome:?}"
    );
    assert_eq!(retry_managers[&peer_b].attempt_count(), 0);
    assert_eq!(retry_managers[&peer_a].attempt_count(), 2);
}

#[tokio::test]
async fn a_probe_answer_under_the_name_of_this_node_leaves_its_entry_as_it_stands() {
    use super::NodeUpdate;

    let own = NodeState {
        address: "127.0.0.1:9".to_string(),
        version: 4,
        ..node("self")
    };
    let state = Arc::new(RwLock::new(BTreeMap::from([(
        "self".to_string(),
        own.clone(),
    )])));
    let controller = GossipController::new(
        Arc::clone(&state),
        "127.0.0.1:9".parse().unwrap(),
        "self",
        Vec::new(),
        Dialer::new(None),
        Arc::default(),
    );

    for status in [NodeStatus::Leaving, NodeStatus::Alive] {
        let probe = Probe::start(&own, &state.read(), "self");
        controller
            .record_answer(
                &probe,
                NodeUpdate {
                    name: "self".to_string(),
                    address: "127.0.0.1:7".to_string(),
                    status: status as i32,
                },
            )
            .await;
        assert_eq!(
            state.read().get("self"),
            Some(&own),
            "an answer under the name of this node moved its entry ({status:?})"
        );
    }
}

#[test]
fn a_probe_answer_makes_a_discovered_entry_the_members_own() {
    use super::NodeUpdate;

    let state = Arc::new(RwLock::new(BTreeMap::new()));
    ready_pod(&state, "peer-a", "127.0.0.1:1");
    assert!(crate::is_discovered(&state.read()["peer-a"]));
    let answer = NodeUpdate {
        name: "peer-a".to_string(),
        address: "127.0.0.1:2".to_string(),
        status: NodeStatus::Alive as i32,
    };
    let pod = state.read()["peer-a"].clone();
    let probe = Probe::start(&pod, &state.read(), "self");
    let entry =
        GossipController::record_in_table(&state, "self", &probe, &answer).expect("recorded");
    assert!(!crate::is_discovered(&entry), "{entry:?}");
}

#[test]
fn a_discovered_entry_answered_under_another_name_turns_down() {
    use super::NodeUpdate;

    let state = Arc::new(RwLock::new(BTreeMap::new()));
    ready_pod(&state, "r1", "127.0.0.1:1");
    let answer = |name: &str| NodeUpdate {
        name: name.to_string(),
        address: "127.0.0.1:1".to_string(),
        status: NodeStatus::Alive as i32,
    };
    let probed = state.read()["r1"].clone();
    let probe = Probe::start(&probed, &state.read(), "self");
    GossipController::record_in_table(&state, "self", &probe, &answer("r1"));
    let status = |name: &str| state.read()[name].status;
    assert_eq!(status("r1"), NodeStatus::Alive as i32, "its own name");
    ready_pod(&state, "r2", "127.0.0.1:1");
    let pod = state.read()["r2"].clone();
    let alias = Probe::start(&pod, &state.read(), "self");
    GossipController::record_in_table(&state, "self", &alias, &answer("Mesh_ab"));
    assert_eq!(status("r2"), NodeStatus::Down as i32, "another name");
    assert!(crate::is_discovered(&state.read()["r2"]));
}

#[test]
fn only_a_direct_reply_retires_the_previous_member_at_a_reused_socket() {
    use super::NodeUpdate;

    let replacement = NodeUpdate {
        name: "Mesh_ab".into(),
        address: "127.0.0.1:2".into(),
        status: NodeStatus::Alive as i32,
    };
    for name in ["peer-b", INIT_PEER_NAME, "init_peer_1"] {
        let peer = node(name);
        let (controller, state, _) = controller_with_peer(peer.clone());
        let probe = Probe::start(&peer, &state.read(), "self");
        assert!(!GossipController::record_relayed_answer(
            &state,
            "self",
            &probe,
            "relay",
            &replacement,
        ));
        assert_eq!(state.read()[name], peer);
        assert!(!state.read().contains_key("Mesh_ab"));

        let member = GossipController::record_in_table(&state, "self", &probe, &replacement)
            .expect("the new member answered directly");
        assert_eq!(member.address, replacement.address);
        assert_eq!(
            controller.probe_targets(),
            BTreeMap::from([(member.name.clone(), member)])
        );
        assert_eq!(
            state.read()[name],
            NodeState {
                status: NodeStatus::Down as i32,
                version: 2,
                ..peer
            }
        );
    }
}

#[test]
fn a_retirement_leaves_a_members_word_that_replaced_the_probed_entry() {
    use super::NodeUpdate;

    let state = Arc::new(RwLock::new(BTreeMap::new()));
    ready_pod(&state, "r1", "127.0.0.1:1");
    let probed = state.read()["r1"].clone();
    let probe = Probe::start(&probed, &state.read(), "self");
    let word = NodeState {
        address: "127.0.0.1:2".to_string(),
        ..node("r1")
    };
    state.write().insert("r1".to_string(), word.clone());
    let answer = NodeUpdate {
        name: "Mesh_zz".to_string(),
        address: "127.0.0.1:1".to_string(),
        status: NodeStatus::Alive as i32,
    };
    GossipController::record_in_table(&state, "self", &probe, &answer);
    assert_eq!(state.read()["r1"], word);
}

#[test]
fn a_retired_alias_stays_down_while_its_pod_keeps_its_address() {
    use super::NodeUpdate;

    let state = Arc::new(RwLock::new(BTreeMap::new()));
    ready_pod(&state, "r1", "127.0.0.1:1");
    let probed = state.read()["r1"].clone();
    let answer = NodeUpdate {
        name: "Mesh_ab".to_string(),
        address: "127.0.0.1:1".to_string(),
        status: NodeStatus::Alive as i32,
    };
    let probe = Probe::start(&probed, &state.read(), "self");
    GossipController::record_in_table(&state, "self", &probe, &answer);
    assert!(!ready_pod(&state, "r1", "127.0.0.1:1"));
    assert_eq!(state.read()["r1"].status, NodeStatus::Down as i32);
    assert!(ready_pod(&state, "r1", "127.0.0.1:3"));
    assert_eq!(state.read()["r1"].status, NodeStatus::Alive as i32);
}

#[tokio::test]
async fn a_failed_probe_writes_its_verdict_only_over_the_entry_it_read() {
    let addr: SocketAddr = "127.0.0.1:2".parse().expect("this node's address");
    let own = NodeState {
        address: addr.to_string(),
        ..node("self")
    };
    let state = Arc::new(RwLock::new(BTreeMap::from([("self".to_string(), own)])));
    let controller = GossipController::new(
        Arc::clone(&state),
        addr,
        "self",
        Vec::new(),
        Dialer::new(None),
        Arc::default(),
    );
    let probe = |read: NodeState| {
        let controller = &controller;
        async move {
            let target = DialTarget::member(read);
            tokio::time::timeout(Duration::from_secs(30), controller.connect_to_peer(&target))
                .await
                .expect("the probe ends")
        }
    };

    let read = node("member");
    let left = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..read.clone()
    };
    state.write().insert("member".to_string(), left.clone());
    assert!(probe(read.clone()).await.is_err(), "the probe fails");
    assert_eq!(
        state.read().get("member"),
        Some(&left),
        "a leave taken while the probe ran stands"
    );

    state.write().insert("member".to_string(), read.clone());
    assert!(probe(read.clone()).await.is_err(), "the probe fails");
    assert_eq!(
        state.read().get("member"),
        Some(&NodeState {
            status: NodeStatus::Suspected as i32,
            version: 2,
            ..read
        }),
        "the entry the probe read turns Suspected one version on"
    );
}

#[test]
fn probe_verdict_advances_matching_live_or_suspected_and_skips_stale_down_or_leaving() {
    let with_status = |status: NodeStatus, version: u64| NodeState {
        status: status as i32,
        version,
        ..node("peer-a")
    };

    let init = with_status(NodeStatus::Init, 1);
    let from_init =
        GossipController::probe_verdict(&init, &init).expect("Init advances to Suspected");
    assert_eq!(
        (from_init.status, from_init.version),
        (NodeStatus::Suspected as i32, 2),
        "Init should become Suspected at version 2"
    );

    let alive = with_status(NodeStatus::Alive, 1);
    let from_alive =
        GossipController::probe_verdict(&alive, &alive).expect("Alive advances to Suspected");
    assert_eq!(
        (from_alive.status, from_alive.version),
        (NodeStatus::Suspected as i32, 2),
        "Alive should become Suspected at version 2"
    );

    let suspected = with_status(NodeStatus::Suspected, 2);
    let from_suspected = GossipController::probe_verdict(&suspected, &suspected)
        .expect("Suspected advances to Down");
    assert_eq!(
        (from_suspected.status, from_suspected.version),
        (NodeStatus::Down as i32, 3),
        "Suspected should become Down at version 3"
    );

    for terminal in [NodeStatus::Down, NodeStatus::Leaving] {
        let held = with_status(terminal, 2);
        assert_eq!(
            GossipController::probe_verdict(&held, &held),
            None,
            "a member already held {terminal:?} must receive no failure verdict even when probed matches"
        );
    }

    assert_eq!(
        GossipController::probe_verdict(&with_status(NodeStatus::Alive, 2), &alive),
        None,
        "a newer version in the table must suppress the stale probe verdict"
    );
    assert_eq!(
        GossipController::probe_verdict(&with_status(NodeStatus::Suspected, 1), &alive),
        None,
        "a changed status in the table must suppress the stale probe verdict"
    );
}

#[tokio::test]
async fn a_failed_probe_leaves_a_leaving_or_down_member_as_it_stands() {
    use tokio::sync::oneshot;

    use crate::{
        gossip_service::GossipService,
        tests::test_utils::{bind_node, wait_for},
    };

    let dead_socket = non_listening_socket();
    let dead_addr = dead_socket.local_addr().expect("non-listening port");

    let (listener, self_addr) = bind_node().await;
    let self_node = NodeState {
        name: "self".to_string(),
        address: self_addr.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::new(),
    };
    let peer_alive = NodeState {
        name: "peer-a".to_string(),
        address: dead_addr.to_string(),
        status: NodeStatus::Alive as i32,
        version: 1,
        metadata: HashMap::new(),
    };
    let state = Arc::new(RwLock::new(BTreeMap::from([
        ("self".to_string(), self_node),
        ("peer-a".to_string(), peer_alive.clone()),
    ])));

    let prepared = GossipService::new(Arc::clone(&state), self_addr, self_addr, "self")
        .prepare(Some(listener))
        .await
        .expect("prepare test gossip service");
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    #[expect(
        clippy::disallowed_methods,
        reason = "test gossip listener runs in the background for the duration of the assertion"
    )]
    let server_task = tokio::spawn(async move {
        let _ = prepared
            .serve(async move {
                let _ = shutdown_rx.await;
            })
            .await;
    });
    wait_for(
        || std::net::TcpStream::connect(self_addr).is_ok(),
        Duration::from_secs(5),
        "test gossip listener started",
    )
    .await;

    let controller = GossipController::new(
        Arc::clone(&state),
        self_addr,
        "self",
        Vec::new(),
        Dialer::new(None),
        Arc::default(),
    );

    let peer_leaving = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..peer_alive.clone()
    };
    state
        .write()
        .insert("peer-a".to_string(), peer_leaving.clone());
    for probed in [peer_alive.clone(), peer_leaving] {
        assert!(
            controller
                .connect_to_peer(&DialTarget::member(probed))
                .await
                .is_err(),
            "probing a non-listening port while Leaving must fail"
        );
        let entry = state.read()["peer-a"].clone();
        assert_eq!(
            (entry.status, entry.version),
            (NodeStatus::Leaving as i32, 2),
            "failed probe must not overwrite Leaving with Suspected"
        );
    }

    state
        .write()
        .insert("peer-a".to_string(), peer_alive.clone());
    assert!(
        controller
            .connect_to_peer(&DialTarget::member(peer_alive.clone()))
            .await
            .is_err(),
        "probing a non-listening port while Alive must fail"
    );
    let suspected = state.read()["peer-a"].clone();
    assert_eq!(
        (suspected.status, suspected.version),
        (NodeStatus::Suspected as i32, 2),
        "first failed probe should move Alive to Suspected at version 2"
    );

    assert!(
        controller
            .connect_to_peer(&DialTarget::member(suspected))
            .await
            .is_err(),
        "probing a non-listening port while Suspected must fail"
    );
    let down = state.read()["peer-a"].clone();
    assert_eq!(
        (down.status, down.version),
        (NodeStatus::Down as i32, 3),
        "second failed probe should move Suspected to Down at version 3"
    );

    for probed in [down, peer_alive] {
        assert!(
            controller
                .connect_to_peer(&DialTarget::member(probed))
                .await
                .is_err(),
            "probing a non-listening port while Down must fail"
        );
        let entry = state.read()["peer-a"].clone();
        assert_eq!(
            (entry.status, entry.version),
            (NodeStatus::Down as i32, 3),
            "a further failed probe must not regress Down back to Suspected"
        );
    }

    let _ = shutdown_tx.send(());
    let _ = server_task.await;
    drop(dead_socket);
}

fn controller_with_peer(peer: NodeState) -> (GossipController, ClusterState, NodeState) {
    let own = NodeState {
        address: "127.0.0.1:9".into(),
        ..node("self")
    };
    let state = Arc::new(RwLock::new(BTreeMap::from([
        (own.name.clone(), own.clone()),
        (peer.name.clone(), peer),
    ])));
    let controller = GossipController::new(
        Arc::clone(&state),
        own.address.parse().expect("own socket"),
        "self",
        vec![
            SocketAddr::from(([127, 0, 0, 1], 3)),
            SocketAddr::from(([127, 0, 0, 1], 4)),
        ],
        Dialer::new(None),
        Arc::default(),
    );
    (controller, state, own)
}

#[test]
fn a_ready_socket_is_probed_without_reopening_the_departing_owner() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let (controller, state, own) = controller_with_peer(leave.clone());
    let members = MemberTable::new(Arc::clone(&state), "self");
    assert!(controller.probe_targets().is_empty());
    let reported = |address: &str| {
        let peer = NodeState {
            address: address.into(),
            ..node("r1")
        };
        write_member(&mut state.write(), "self", Write::Peer(peer));
    };
    reported("127.0.0.1:1");
    reported("127.0.0.1:5");
    assert_eq!(controller.probe_targets()["r1"].address, "127.0.0.1:5");
    assert_eq!(
        Probe::state_sync(&state.read(), "self").nodes,
        [leave.clone(), own.clone()]
    );
    for address in ["127.0.0.1:1", "127.0.0.1:2"] {
        members.pod_ready("r1", address.to_string());
        reported("127.0.0.1:5");
        assert_eq!(state.read()["r1"], leave);
        let targets = controller.probe_targets();
        assert_eq!(targets["r1"].address, address);
        assert!(Probe::can_relay(&state.read(), "self", &targets["r1"]));
        let probe = Probe::start(&targets["r1"], &state.read(), "self");
        let draining = NodeUpdate {
            name: leave.name.clone(),
            address: address.to_owned(),
            status: NodeStatus::Leaving as i32,
        };
        assert!(GossipController::record_in_table(&state, "self", &probe, &draining).is_none());
        assert_eq!(controller.probe_targets(), targets, "retry after a leave");
        let mut join = join_at(0);
        let no_retries = HashMap::new();
        let peers = [0, 1, 2, 3].map(|round| {
            controller
                .peer_to_dial(&targets, round, &mut join, &no_retries)
                .expect("a peer")
                .node
                .name
        });
        assert_eq!(peers, ["init_peer", "r1", "init_peer_1", "r1"]);
        let sent = Probe::state_sync(&state.read(), "self");
        assert_eq!(sent.nodes, [leave.clone(), own.clone()]);
        assert!(!controller.has_another_member());
        members.pod_not_ready_at("r1", None);
        let peer = controller.probe_targets();
        assert_eq!(
            peer["r1"].address, "127.0.0.1:5",
            "the peer's report outlives the pod"
        );
        assert!(!Probe::can_relay(&state.read(), "self", &targets["r1"]));
        members.pod_ready("r1", address.to_string());
        members.pod_deleted("r1");
        assert_eq!(state.read()["r1"], leave);
        assert_eq!(
            controller.probe_targets(),
            peer,
            "the peer's report outlives the pod"
        );
        assert!(!Probe::can_relay(&state.read(), "self", &targets["r1"]));
    }
    members.pod_ready("r1", leave.address.clone());
    let (_, leaving) = write_member(&mut state.write(), "self", Write::Leave).expect("own leave");
    assert_eq!(leaving.metadata, own.metadata, "no local sockets broadcast");
}

#[test]
fn an_ordinary_answer_keeps_the_ready_socket_for_a_later_restart() {
    use NodeStatus::{Alive, Down, Leaving};

    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let socket = "127.0.0.1:1";
    for (target, advertised) in [
        ("r1", socket),
        ("r1", "127.0.0.1:2"),
        ("pod", "127.0.0.1:2"),
    ] {
        for status in [Leaving, Down] {
            let (controller, state, own) = controller_with_peer(node("r1"));
            ready_pod(&state, target, socket);
            let reply = NodeUpdate {
                name: "r1".into(),
                address: advertised.into(),
                status: Alive as i32,
            };
            for name in [target, "r1"] {
                let targets = controller.probe_targets();
                let probe = Probe::start(&targets[name], &state.read(), "self");
                GossipController::record_in_table(&state, "self", &probe, &reply)
                    .expect("ordinary confirmation");
            }
            let departed = NodeState {
                status: status as i32,
                version: 3,
                address: advertised.into(),
                ..node("r1")
            };
            write_member(&mut state.write(), "self", Write::Peer(departed.clone()));
            let targets = controller.probe_targets();
            assert_eq!(
                targets.get(target).map(|peer| peer.address.as_str()),
                Some(socket),
                "{target}, {advertised}, {status:?}"
            );
            assert!(!controller.has_another_member());
            assert_eq!(state.read()["r1"], departed);
            let members = MemberTable::new(Arc::clone(&state), "self");
            members.pod_deleted(target);
            assert!(controller.probe_targets().is_empty());
            assert_eq!(probe_reports(&state.read()["self"]), probe_reports(&own));
        }
    }
}

#[test]
fn a_ready_relist_before_a_leave_keeps_the_retired_alias_in_reach() {
    use super::{write_member, NodeUpdate, Write};

    let member = NodeState {
        address: "127.0.0.1:2".into(),
        ..node("member")
    };
    let (controller, state, own) = controller_with_peer(member.clone());
    let socket = "127.0.0.1:1";
    assert!(ready_pod(&state, "pod", socket));
    let pod = state.read()["pod"].clone();
    let probe = Probe::start(&pod, &state.read(), "self");
    let reply = NodeUpdate {
        name: member.name.clone(),
        address: member.address.clone(),
        status: NodeStatus::Alive as i32,
    };
    GossipController::record_in_table(&state, "self", &probe, &reply);
    let alias = state.read()["pod"].clone();
    assert_eq!(alias.status, NodeStatus::Down as i32);
    assert!(!ready_pod(&state, "pod", socket));
    assert!(!controller.probe_targets().contains_key("pod"));

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: member.version + 1,
        ..member
    };
    write_member(&mut state.write(), "self", Write::Peer(leave.clone()));
    let targets = controller.probe_targets();
    assert_eq!(targets.get("pod"), Some(&alias));
    assert_eq!(state.read()["member"], leave);
    assert!(!controller.has_another_member());
    let mut join = join_at(0);
    let no_retries = HashMap::new();
    assert_eq!(
        controller
            .peer_to_dial(&targets, 0, &mut join, &no_retries)
            .expect("join peer")
            .node
            .name,
        "init_peer"
    );
    assert_eq!(
        controller
            .peer_to_dial(&targets, 1, &mut join, &no_retries)
            .expect("alias")
            .node,
        alias
    );
    let retry = Probe::start(&targets["pod"], &state.read(), "self");
    assert!(GossipController::record_relayed_answer(
        &state, "self", &retry, "relay", &reply,
    ));
    assert_eq!(state.read()["member"].status, NodeStatus::Alive as i32);
    assert_eq!(state.read()["pod"], alias);
    assert!(Probe::state_sync(&state.read(), "self")
        .nodes
        .contains(&own));
    for (status, version) in [(NodeStatus::Leaving, 4), (NodeStatus::Down, 6)] {
        let gone = NodeState {
            version,
            status: status as i32,
            ..leave.clone()
        };
        write_member(&mut state.write(), "self", Write::Peer(gone));
        let targets = controller.probe_targets();
        assert_eq!(targets.get("pod"), Some(&alias), "after {status:?}");
        let retry = Probe::start(&targets["pod"], &state.read(), "self");
        let restored = GossipController::record_in_table(&state, "self", &retry, &reply)
            .expect("the same pod can restore its member again");
        assert_eq!(restored.version, version + 1);
        assert!(!controller.probe_targets().contains_key("pod"));
    }
}

/// Holding the port without listening makes dials fail and keeps other tests off it.
fn non_listening_socket() -> TcpSocket {
    use std::net::Ipv4Addr;

    let socket = TcpSocket::new_v4().expect("TCP socket");
    socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .expect("bind");
    socket
}

#[tokio::test]
async fn a_first_pod_socket_is_tried_without_displacing_the_confirmed_address() {
    use NodeStatus::{Alive, Suspected};

    use super::NodeUpdate;

    let socket = non_listening_socket();
    let address = socket.local_addr().expect("pod socket").to_string();
    for status in [Alive, Suspected] {
        for responder in [None, Some("r1"), Some("other")] {
            let member = NodeState {
                status: status as i32,
                version: 5,
                ..node("r1")
            };
            let (controller, state, _) = controller_with_peer(member.clone());
            assert!(!ready_pod(&state, "r1", &address));
            assert_eq!(state.read()["r1"], member);
            let target = controller.probe_targets()["r1"].clone();
            assert_eq!(target.address, address);
            assert!(Probe::can_relay(&state.read(), "self", &target));
            if let Some(name) = responder {
                let probe = Probe::start(&target, &state.read(), "self");
                let reply = NodeUpdate {
                    name: name.into(),
                    address: if name == "r1" {
                        member.address.clone()
                    } else {
                        address.clone()
                    },
                    status: Alive as i32,
                };
                GossipController::record_in_table(&state, "self", &probe, &reply)
                    .expect("the answering member is recorded");
                assert_eq!(state.read()[name].status(), Alive);
            } else {
                assert!(controller
                    .connect_to_peer(&DialTarget::member(target))
                    .await
                    .is_err());
            }
            let mut expected = member;
            if responder == Some("r1") {
                expected.status = Alive as i32;
            }
            assert_eq!(state.read()["r1"], expected, "{status:?}, {responder:?}");
            assert_eq!(controller.probe_targets()["r1"], expected);
            assert!(!ready_pod(&state, "r1", &address));
            assert_eq!(state.read()["r1"], expected, "unchanged relist");
        }
    }
}

#[tokio::test]
async fn a_ready_event_during_a_failed_relay_keeps_the_socket_for_another_probe() {
    use crate::tests::test_utils::bind_node;

    let pod = non_listening_socket();
    let socket = pod.local_addr().expect("pod address").to_string();
    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let (controller, state, _) = controller_with_peer(leave.clone());
    let (listener, address) = bind_node().await;
    let relay = NodeState {
        address: address.to_string(),
        ..node("relay")
    };
    state.write().insert(relay.name.clone(), relay);
    ready_pod(&state, "r1", &socket);
    let target = DialTarget::member(controller.probe_targets()["r1"].clone());
    let pending = controller.connect_to_peer(&target);
    tokio::pin!(pending);
    let (connection, _) = tokio::select! {
        accepted = listener.accept() => accepted.expect("relay connection"),
        result = &mut pending => panic!("probe ended before the relay accepted it: {result:?}"),
    };
    ready_pod(&state, "r1", &socket);
    drop(listener);
    drop(connection);

    assert!(pending.await.is_err());
    assert_eq!(controller.probe_targets().get("r1"), Some(&target.node));
    assert_eq!(state.read()["r1"], leave);
}

#[tokio::test]
async fn a_failed_restart_probe_expires_only_the_socket_it_tried() {
    use NodeStatus::{Down, Leaving, Suspected};

    use super::{write_member, NodeUpdate, Write};

    let pod = non_listening_socket();
    let peer = non_listening_socket();
    let pod_address = pod.local_addr().expect("pod address").to_string();
    let advertised = peer.local_addr().expect("advertised address").to_string();
    for (status, watch_first) in [
        (Leaving, true),
        (Leaving, false),
        (Down, false),
        (Down, true),
    ] {
        let departed = NodeState {
            status: status as i32,
            version: 2,
            address: advertised.clone(),
            ..node("r1")
        };
        let (controller, state, own) = controller_with_peer(departed.clone());
        let report = || {
            let member = NodeState {
                address: advertised.clone(),
                ..node("r1")
            };
            write_member(&mut state.write(), "self", Write::Peer(member));
        };
        if watch_first {
            ready_pod(&state, "r1", &pod_address);
            report();
        } else {
            report();
            ready_pod(&state, "r1", &pod_address);
        }
        if status == Down {
            for expected in [Suspected, Down] {
                let pod = controller.probe_targets()["r1"].clone();
                let missed = GossipController::probe_verdict(&pod, &pod).expect("pod probe");
                assert_eq!(missed.status(), expected);
                write_member(&mut state.write(), "self", Write::Peer(missed));
            }
        }
        let held = state.read()["r1"].clone();
        assert_eq!(held.status(), status);
        assert!(
            Probe::can_relay(&state.read(), "self", &departed),
            "lost the advertised socket after {status:?}, watch first={watch_first}"
        );
        let mut retries = HashMap::from([(PeerKey::Member("r1".into()), Default::default())]);
        for socket in [&pod, &peer] {
            controller
                .dialer
                .channel("r1", socket.local_addr().expect("bound socket"))
                .await
                .expect("cached channel");
        }
        controller.periodic_gc(60, &mut retries);
        assert_eq!(retries.len(), 1);
        assert_eq!(controller.dialer.channel_count(), 2, "both can relay");
        for address in [&pod_address, &advertised] {
            let target = controller.probe_targets()["r1"].clone();
            assert_eq!(&target.address, address);
            assert!(controller
                .connect_to_peer(&DialTarget::member(target.clone()))
                .await
                .is_err());
            assert!(!Probe::can_relay(&state.read(), "self", &target));
            assert_eq!(state.read()["r1"], held);
        }
        assert!(controller.probe_targets().is_empty());
        assert_eq!(probe_reports(&state.read()["self"]), own);
        controller.periodic_gc(120, &mut retries);
        assert!(retries.is_empty());
        assert_eq!(controller.dialer.channel_count(), 0, "both sockets expired");
        report();
        let targets = controller.probe_targets();
        let probe = Probe::start(&targets["r1"], &state.read(), "self");
        let answer = NodeUpdate {
            name: "r1".into(),
            address: advertised.clone(),
            status: NodeStatus::Alive as i32,
        };
        let member = GossipController::record_in_table(&state, "self", &probe, &answer)
            .expect("a new report allows another probe");
        assert_eq!(member.address, advertised);
        assert_eq!(member.version, held.version + 1);
        assert!(!crate::is_discovered(&member));
        assert_eq!(probe_reports(&state.read()["self"]), own);
    }
}

#[test]
fn a_reply_sent_before_the_pod_went_away_cannot_restore_its_member() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let socket = "127.0.0.1:5";
    let alive = NodeUpdate {
        name: "r1".into(),
        address: socket.into(),
        status: NodeStatus::Alive as i32,
    };
    let withdrawals: [fn(&MemberTable); 3] = [
        |members| drop(members.pod_not_ready_at("r1", None)),
        |members| drop(members.pod_deleted("r1")),
        |members| members.pod_replaced("r1"),
    ];
    for (case, withdraw) in withdrawals.into_iter().enumerate() {
        let (controller, state, _) = controller_with_peer(leave.clone());
        let members = MemberTable::new(Arc::clone(&state), "self");
        let peer = NodeState {
            address: socket.into(),
            ..node("r1")
        };
        write_member(&mut state.write(), "self", Write::Peer(peer));
        let targets = controller.probe_targets();
        assert_eq!(targets["r1"].address, socket);
        let sent = Probe::start(&targets["r1"], &state.read(), "self");
        members.pod_ready("r1", socket.into());
        withdraw(&members);
        assert_eq!(
            controller.probe_targets(),
            targets,
            "case {case}: the report stays"
        );
        assert!(
            GossipController::record_in_table(&state, "self", &sent, &alive).is_none(),
            "case {case}"
        );
        assert_eq!(state.read()["r1"], leave, "case {case}");
        let fresh = Probe::start(&targets["r1"], &state.read(), "self");
        let back = GossipController::record_in_table(&state, "self", &fresh, &alive)
            .expect("a probe sent after the pod left still counts");
        assert_eq!(back.status, NodeStatus::Alive as i32, "case {case}");
    }
}

#[test]
fn a_failed_pod_probe_does_not_hide_the_pod_going_away() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let socket = "127.0.0.1:5";
    let alive = NodeUpdate {
        name: "r1".into(),
        address: socket.into(),
        status: NodeStatus::Alive as i32,
    };
    let withdrawals: [fn(&MemberTable); 2] = [
        |members| drop(members.pod_not_ready_at("r1", None)),
        |members| drop(members.pod_deleted("r1")),
    ];
    for (case, withdraw) in withdrawals.into_iter().enumerate() {
        let (controller, state, _) = controller_with_peer(leave.clone());
        let members = MemberTable::new(Arc::clone(&state), "self");
        let peer = NodeState {
            address: socket.into(),
            ..node("r1")
        };
        write_member(&mut state.write(), "self", Write::Peer(peer));
        members.pod_ready("r1", "127.0.0.1:6".into());
        let sync = Probe::state_sync(&state.read(), "self");
        let own = sync.nodes.iter().find(|node| node.name == "self");
        assert!(
            own.is_some_and(|own| !own.metadata.keys().any(|key| key.starts_with("pod-seen:"))),
            "case {case}: what this node saw stays local"
        );
        let pod_first = controller.probe_targets();
        assert_eq!(pod_first["r1"].address, "127.0.0.1:6", "case {case}");
        let tried = Probe::start(&pod_first["r1"], &state.read(), "self");
        write_member(
            &mut state.write(),
            "self",
            Write::Retire {
                probe: &tried,
                answered: None,
            },
        );
        let targets = controller.probe_targets();
        assert_eq!(targets["r1"].address, socket, "case {case}");
        let sent = Probe::start(&targets["r1"], &state.read(), "self");
        withdraw(&members);
        assert!(
            GossipController::record_in_table(&state, "self", &sent, &alive).is_none(),
            "case {case}: a reply sent before the pod went away"
        );
        assert_eq!(state.read()["r1"], leave, "case {case}");
    }
}

#[test]
fn a_relist_of_a_pod_still_not_ready_keeps_a_later_reply() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let socket = "127.0.0.1:5";
    let alive = NodeUpdate {
        name: "r1".into(),
        address: socket.into(),
        status: NodeStatus::Alive as i32,
    };
    let (controller, state, _) = controller_with_peer(leave);
    let members = MemberTable::new(Arc::clone(&state), "self");
    let peer = NodeState {
        address: socket.into(),
        ..node("r1")
    };
    write_member(&mut state.write(), "self", Write::Peer(peer));
    members.pod_ready("r1", socket.into());
    members.pod_not_ready_at("r1", None);
    let targets = controller.probe_targets();
    let fresh = Probe::start(&targets["r1"], &state.read(), "self");
    members.pod_not_ready_at("r1", None);
    let back = GossipController::record_in_table(&state, "self", &fresh, &alive)
        .expect("a relist is no new withdrawal");
    assert_eq!(back.status, NodeStatus::Alive as i32);
}

#[test]
fn a_reply_sent_while_the_pod_terminates_cannot_restore_its_member() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let socket = "127.0.0.1:5";
    let alive = NodeUpdate {
        name: "r1".into(),
        address: socket.into(),
        status: NodeStatus::Alive as i32,
    };
    let (controller, state, _) = controller_with_peer(leave.clone());
    let members = MemberTable::new(Arc::clone(&state), "self");
    let peer = NodeState {
        address: socket.into(),
        ..node("r1")
    };
    write_member(&mut state.write(), "self", Write::Peer(peer));
    members.pod_ready("r1", socket.into());
    members.pod_deleted("r1");
    let targets = controller.probe_targets();
    let sent = Probe::start(&targets["r1"], &state.read(), "self");
    members.pod_deleted("r1");
    assert!(
        GossipController::record_in_table(&state, "self", &sent, &alive).is_none(),
        "a reply sent while the pod terminated"
    );
    assert_eq!(state.read()["r1"], leave);
    let fresh = Probe::start(&targets["r1"], &state.read(), "self");
    let back = GossipController::record_in_table(&state, "self", &fresh, &alive)
        .expect("a probe sent after the removal still counts");
    assert_eq!(back.status, NodeStatus::Alive as i32);
}

#[test]
fn a_deletion_after_not_ready_voids_a_reply_sent_in_between() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let socket = "127.0.0.1:5";
    let alive = NodeUpdate {
        name: "r1".into(),
        address: socket.into(),
        status: NodeStatus::Alive as i32,
    };
    for seen_ready_first in [true, false] {
        let (controller, state, _) = controller_with_peer(leave.clone());
        let members = MemberTable::new(Arc::clone(&state), "self");
        let peer = NodeState {
            address: socket.into(),
            ..node("r1")
        };
        write_member(&mut state.write(), "self", Write::Peer(peer));
        if seen_ready_first {
            members.pod_ready("r1", socket.into());
        }
        members.pod_not_ready_at("r1", None);
        let targets = controller.probe_targets();
        let sent = Probe::start(&targets["r1"], &state.read(), "self");
        members.pod_deleted("r1");
        assert!(
            GossipController::record_in_table(&state, "self", &sent, &alive).is_none(),
            "ready first {seen_ready_first}: a reply sent before the deletion"
        );
        assert_eq!(state.read()["r1"], leave, "ready first {seen_ready_first}");
        let fresh = Probe::start(&targets["r1"], &state.read(), "self");
        let back = GossipController::record_in_table(&state, "self", &fresh, &alive)
            .expect("a probe sent after the deletion still counts");
        assert_eq!(back.status, NodeStatus::Alive as i32);
    }
}

#[test]
fn a_replaced_pod_at_the_same_socket_is_not_retired_by_the_old_pods_reply() {
    use super::NodeUpdate;
    use crate::MemberTable;

    let socket = "127.0.0.1:7";
    let (_, state, _) = controller_with_peer(node("other"));
    let members = MemberTable::new(Arc::clone(&state), "self");
    assert!(ready_pod(&state, "r1", socket));
    let held = state.read()["r1"].clone();
    let probe = Probe::start(&held, &state.read(), "self");
    members.pod_replaced("r1");
    let (_, fresh) = members
        .pod_ready("r1", socket.into())
        .expect("a new version");
    let stale = NodeUpdate {
        name: "Mesh_ab".into(),
        address: socket.into(),
        status: NodeStatus::Alive as i32,
    };
    assert!(GossipController::record_in_table(&state, "self", &probe, &stale).is_none());
    assert_eq!(state.read()["r1"], fresh, "not retired as an alias");
}

#[test]
fn a_restart_probe_expires_only_the_observation_it_used() {
    use super::{write_member, NodeUpdate, Write};

    #[derive(Clone, Copy, Debug)]
    enum Event {
        Ready,
        Report,
        Deleted,
        Replaced,
    }
    use Event::{Deleted, Ready, Replaced, Report};

    // Before and during the dial, whether another name can join, retries after failure or reply.
    type Case<'a> = (&'a [Event], &'a [Event], bool, usize, usize);
    let cases: &[Case<'_>] = &[
        (&[Ready], &[], true, 0, 0),
        (&[Report], &[], true, 0, 0),
        (&[Ready], &[Ready], true, 1, 1),
        (&[Report], &[Report], true, 1, 1),
        (&[Ready], &[Report], true, 1, 1),
        (&[Report], &[Ready], false, 1, 2),
        (&[Ready], &[Deleted], false, 0, 0),
        (&[Ready], &[Deleted, Ready], false, 1, 1),
        (&[Ready], &[Replaced, Ready], false, 1, 1),
        (&[Ready, Report, Deleted], &[], true, 0, 0),
        (&[Report, Ready], &[Replaced], false, 1, 1),
        (&[Ready, Report], &[], true, 1, 1),
        (&[Report, Ready], &[], true, 1, 1),
    ];
    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    for &(before, during, joins, failed, replied) in cases {
        for (answered, retries) in [(false, failed), (true, replied)] {
            let (controller, state, own) = controller_with_peer(leave.clone());
            let apply = |event| {
                let change = match event {
                    Ready => Write::Ready {
                        name: "r1",
                        address: leave.address.clone(),
                    },
                    Report => Write::Peer(node("r1")),
                    Deleted => Write::Deleted("r1"),
                    Replaced => Write::Replaced("r1"),
                };
                write_member(&mut state.write(), "self", change);
            };
            let fail = |probe: &Probe<'_>| {
                write_member(
                    &mut state.write(),
                    "self",
                    Write::Retire {
                        probe,
                        answered: None,
                    },
                );
            };
            for &event in before {
                apply(event);
            }
            let targets = controller.probe_targets();
            let pending = Probe::start(&targets["r1"], &state.read(), "self");
            for &event in during {
                apply(event);
            }
            if answered {
                let reply = NodeUpdate {
                    name: "replacement".into(),
                    address: leave.address.clone(),
                    status: NodeStatus::Alive as i32,
                };
                let recorded = GossipController::record_in_table(&state, "self", &pending, &reply);
                assert_eq!(recorded.is_some(), joins, "{before:?} then {during:?}");
                assert_eq!(state.read().contains_key("replacement"), joins);
            } else {
                fail(&pending);
            }
            for _ in 0..retries {
                let next = controller.probe_targets();
                assert_eq!(
                    next.get("r1"),
                    Some(&leave),
                    "{before:?} then {during:?}, answered={answered}"
                );
                let fresh = Probe::start(&next["r1"], &state.read(), "self");
                fail(&fresh);
            }
            assert!(!controller.probe_targets().contains_key("r1"));
            assert_eq!(state.read()["r1"], leave);
            assert_eq!(probe_reports(&state.read()["self"]), own);
        }
    }
}

#[test]
fn a_new_name_joins_separately_and_cannot_cancel_a_later_probe() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    let (controller, state, own) = controller_with_peer(leave.clone());
    let members = MemberTable::new(Arc::clone(&state), "self");
    let address = "127.0.0.1:2".to_string();
    members.pod_ready("r1", address.clone());
    let targets = controller.probe_targets();
    let probe = Probe::start(&targets["r1"], &state.read(), "self");
    let reply = NodeUpdate {
        name: "replacement".into(),
        address,
        status: NodeStatus::Alive as i32,
    };
    GossipController::record_in_table(&state, "self", &probe, &reply);
    assert_eq!(state.read()["r1"], leave);
    assert_eq!(probe_reports(&state.read()["self"]), own);
    let targets = controller.probe_targets();
    assert_eq!(targets.len(), 1);
    assert_eq!(targets["replacement"].address, reply.address);

    let address = "127.0.0.1:5".to_string();
    members.pod_ready("r1", address.clone());
    let targets = controller.probe_targets();
    let pending = Probe::start(&targets["r1"], &state.read(), "self");
    let probe = Probe::start(&targets["r1"], &state.read(), "self");
    let reply = NodeUpdate {
        name: "r1".into(),
        address,
        status: NodeStatus::Alive as i32,
    };
    let restored = GossipController::record_in_table(&state, "self", &probe, &reply)
        .expect("the same name at a new socket");
    assert_eq!(restored.address, reply.address);
    assert_eq!(restored.status, NodeStatus::Alive as i32);
    assert!(Probe::state_sync(&state.read(), "self")
        .nodes
        .contains(&own));

    let next = NodeState {
        version: restored.version + 1,
        status: NodeStatus::Leaving as i32,
        ..restored
    };
    write_member(&mut state.write(), "self", Write::Peer(next.clone()));
    assert_eq!(controller.probe_targets()["r1"], next);
    let late = NodeUpdate {
        name: "other".into(),
        ..reply
    };
    GossipController::record_in_table(&state, "self", &pending, &late);
    assert!(!state.read().contains_key("other"));
    assert_eq!(controller.probe_targets()["r1"], next);
}

#[test]
fn only_a_probe_of_the_current_socket_after_the_latest_leave_restores_the_member() {
    use super::{write_member, NodeUpdate, Write};
    use crate::MemberTable;

    #[derive(Clone, Copy, Debug)]
    enum Event {
        Ready(&'static str),
        Report(&'static str),
        Leave(u64),
        NotReady,
        Deleted,
    }
    use Event::{Deleted, Leave, NotReady, Ready, Report};
    use NodeStatus::{Alive, Leaving};

    const X: &str = "127.0.0.1:1";
    const Y: &str = "127.0.0.1:2";
    let ready = Ready(X);
    let moved = Ready(Y);
    let leave = Leave(2);
    let next = Leave(4);
    type Case<'a> = (
        &'a str,
        &'a [Event],
        &'a [Event],
        NodeStatus,
        u64,
        Option<&'a str>,
    );
    // Target, events before the probe and during it, member after the reply, socket to retry.
    let cases: &[Case<'_>] = &[
        ("r1", &[], &[leave], Leaving, 2, None),
        ("r1", &[ready], &[leave], Leaving, 2, Some(X)),
        ("r1", &[moved], &[leave], Leaving, 2, Some(Y)),
        ("r1", &[], &[leave, moved], Leaving, 2, Some(Y)),
        ("r1", &[], &[moved, leave], Leaving, 2, Some(Y)),
        ("r1", &[moved, leave], &[], Alive, 3, None),
        ("r1", &[leave, moved], &[], Alive, 3, None),
        ("r1", &[leave, ready], &[ready], Alive, 3, None),
        ("r1", &[leave, ready], &[moved], Leaving, 2, Some(Y)),
        ("r1", &[leave, ready], &[moved, ready], Leaving, 2, Some(X)),
        (
            "r1",
            &[leave, ready],
            &[Deleted, ready],
            Leaving,
            2,
            Some(X),
        ),
        (
            "r1",
            &[leave, ready],
            &[NotReady, ready],
            Leaving,
            2,
            Some(X),
        ),
        ("r1", &[leave, ready], &[NotReady], Leaving, 2, None),
        ("r1", &[leave, ready], &[Deleted], Leaving, 2, None),
        ("r1", &[leave, ready], &[next], Leaving, 4, Some(X)),
        ("r1", &[next, ready], &[leave, next], Alive, 5, None),
        ("r1", &[leave, Report(X)], &[moved], Leaving, 2, Some(Y)),
        ("r1", &[leave, Report(X)], &[Report(X)], Alive, 3, None),
        (
            "r1",
            &[leave, Report(X)],
            &[Report(Y), Report(X)],
            Leaving,
            2,
            Some(X),
        ),
        (
            "r1",
            &[leave, Report(X)],
            &[Deleted, ready],
            Leaving,
            2,
            Some(X),
        ),
        ("r1", &[leave, Report(X)], &[Report(Y)], Leaving, 2, Some(Y)),
        ("r1", &[leave, ready], &[Report(Y)], Alive, 3, None),
        ("pod", &[ready], &[leave], Leaving, 2, Some(X)),
        ("pod", &[leave, ready], &[ready], Alive, 3, None),
        ("pod", &[leave, ready], &[next], Leaving, 4, Some(X)),
        ("pod", &[leave, ready], &[moved], Leaving, 2, Some(Y)),
        ("pod", &[leave, ready], &[moved, ready], Leaving, 2, Some(X)),
        ("pod", &[leave, ready], &[NotReady], Leaving, 2, Some(X)),
        ("pod", &[leave, ready], &[Deleted], Leaving, 2, None),
        ("pod", &[leave, ready], &[], Alive, 3, None),
    ];
    for &(target, before, during, status, version, retry) in cases {
        for relayed in [false, true] {
            let case = format!("{target} {before:?} / {during:?}, relayed={relayed}");
            let (controller, state, own) = controller_with_peer(node("r1"));
            let members = MemberTable::new(Arc::clone(&state), "self");
            let mut latest = None;
            let mut apply = |events: &[Event]| {
                for &event in events {
                    match event {
                        Ready(socket) => {
                            members.pod_ready(target, socket.to_owned());
                        }
                        Report(socket) => {
                            let member = NodeState {
                                address: socket.to_owned(),
                                version: 5,
                                ..node("r1")
                            };
                            write_member(&mut state.write(), "self", Write::Peer(member));
                        }
                        Leave(version) => {
                            latest = Some(version.max(latest.unwrap_or(0)));
                            let leave = NodeState {
                                status: Leaving as i32,
                                version,
                                ..node("r1")
                            };
                            write_member(&mut state.write(), "self", Write::Peer(leave));
                        }
                        NotReady => {
                            members.pod_not_ready_at(target, None);
                        }
                        Deleted => {
                            members.pod_deleted(target);
                        }
                    }
                    if let Some(latest) = latest {
                        let table = state.read();
                        let held = &table["r1"];
                        assert_eq!(
                            (held.status(), held.version),
                            (Leaving, latest),
                            "{case} after {event:?}"
                        );
                    }
                }
            };
            apply(before);
            let targets = controller.probe_targets();
            let pending = Probe::start(&targets[target], &state.read(), "self");
            apply(during);
            let reply = NodeUpdate {
                name: "r1".into(),
                address: targets[target].address.clone(),
                status: Alive as i32,
            };
            if relayed {
                assert!(GossipController::record_relayed_answer(
                    &state, "self", &pending, "relay", &reply,
                ));
            } else {
                let recorded = GossipController::record_in_table(&state, "self", &pending, &reply);
                assert_eq!(recorded.is_some(), status == Alive, "{case}");
            }
            let held = state.read()["r1"].clone();
            assert_eq!((held.status(), held.version), (status, version), "{case}");
            if status == Leaving {
                let next = controller.probe_targets();
                assert_eq!(
                    next.get(target).map(|n| n.address.as_str()),
                    retry,
                    "{case}"
                );
                if let Some(target) = next.get(target) {
                    let fresh = Probe::start(target, &state.read(), "self");
                    let reply = NodeUpdate {
                        address: target.address.clone(),
                        ..reply
                    };
                    let member = GossipController::record_in_table(&state, "self", &fresh, &reply)
                        .expect("a fresh probe restores the member");
                    assert_eq!(member.address, reply.address, "{case}");
                    assert_eq!(
                        (member.status(), member.version),
                        (Alive, version + 1),
                        "{case}"
                    );
                }
            }
            let table = state.read();
            assert!(
                Probe::state_sync(&table, "self").nodes.contains(&own),
                "{case}"
            );
            assert!(
                super::restart_targets(&table, "self").next().is_none(),
                "{case}"
            );
        }
    }
}

#[test]
fn odd_round_restart_hints_do_not_starve_a_join_peer() {
    let (node, table, _) = controller_with_peer(at("B", 4));
    let gone = NodeState {
        status: NodeStatus::Down as i32,
        ..at("gone", 7)
    };
    let restart = BTreeMap::from([(gone.name.clone(), gone)]);
    let mut join = JoinState::new(2);
    let no_retries = HashMap::new();
    let mut dials = Vec::new();
    for round in 0..8u64 {
        let peer = if round % 2 == 1 {
            node.peer_to_dial(&restart, round, &mut join, &no_retries)
                .expect("a restart")
        } else {
            round_peer(&node, round, &mut join, &no_retries).expect("a join peer")
        };
        let failed = DialOutcome::Failed {
            error: anyhow::anyhow!("refused"),
            attempt: 1,
            next_delay: Duration::from_secs(1),
        };
        node.seek(&mut join, &peer, &failed);
        dials.push(format!("{round}:{}", peer.node.name));
        if round == 0 {
            let left = NodeState {
                status: NodeStatus::Leaving as i32,
                version: 2,
                ..at("B", 4)
            };
            table.write().insert("B".into(), left);
        }
    }
    assert_eq!(
        dials,
        [
            "0:init_peer",
            "1:gone",
            "2:init_peer_1",
            "3:gone",
            "4:init_peer",
            "5:gone",
            "6:init_peer_1",
            "7:gone",
        ],
        "both join peers rotate across even join turns while restarts keep odd turns"
    );

    let nobody = BTreeMap::new();
    let mut cursor = join_at(0);
    let short = [(&nobody, 0u64), (&restart, 1), (&nobody, 2)].map(|(targets, round)| {
        node.peer_to_dial(targets, round, &mut cursor, &no_retries)
            .expect("a peer")
            .node
            .name
    });
    assert_eq!(short, ["init_peer", "gone", "init_peer_1"]);

    let turns = [
        (&nobody, 0u64),
        (&nobody, 1),
        (&restart, 2),
        (&restart, 3),
        (&restart, 4),
    ];
    let mut cursor = join_at(0);
    let picks = turns.map(|(targets, round)| {
        node.peer_to_dial(targets, round, &mut cursor, &no_retries)
            .expect("a peer")
            .node
            .name
    });
    assert_eq!(
        picks,
        [
            "init_peer",
            "init_peer_1",
            "init_peer",
            "gone",
            "init_peer_1",
        ]
    );

    let three = GossipController::new(
        Arc::new(RwLock::new(BTreeMap::new())),
        "127.0.0.1:9".parse().unwrap(),
        "self",
        vec![
            SocketAddr::from(([127, 0, 0, 1], 1)),
            SocketAddr::from(([127, 0, 0, 1], 2)),
            SocketAddr::from(([127, 0, 0, 1], 3)),
        ],
        Dialer::new(None),
        Arc::default(),
    );
    let mut cursor = join_at(0);
    let rotated = [0u64, 1, 2, 3, 4, 5].map(|round| {
        let targets = if round % 2 == 1 { &restart } else { &nobody };
        three
            .peer_to_dial(targets, round, &mut cursor, &no_retries)
            .expect("a peer")
            .node
            .name
    });
    assert_eq!(
        rotated,
        [
            "init_peer",
            "gone",
            "init_peer_1",
            "gone",
            "init_peer_2",
            "gone",
        ]
    );
}

#[tokio::test]
async fn a_join_peer_in_backoff_does_not_hold_the_join_rotation() {
    let (node, table, _) = controller_with_peer(at("B", 4));
    table.write().remove("B");
    let calls = Arc::new(AtomicUsize::new(0));
    let mut retries = HashMap::new();
    let mut join = join_at(0);
    let mut seen = Vec::new();
    for round in 0..5u64 {
        let peer = round_peer(&node, round, &mut join, &retries).expect("join peer");
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &peer.key,
            connect(&calls, false),
            || node.has_another_member(),
        )
        .await;
        node.seek(&mut join, &peer, &outcome);
        seen.push((peer.key, matches!(outcome, DialOutcome::BackingOff { .. })));
    }
    assert_eq!(
        seen,
        [
            (PeerKey::Join(0), false),
            (PeerKey::Join(1), false),
            (PeerKey::Join(0), true),
            (PeerKey::Join(1), true),
            (PeerKey::Join(0), true),
        ]
    );
}

fn back_off(retries: &mut HashMap<PeerKey, RetryManager>, key: PeerKey) {
    let mgr = retries.entry(key).or_default();
    mgr.attempt_count = 6;
    mgr.last_attempt = Some(Instant::now());
}

fn expire_backoff(retries: &mut HashMap<PeerKey, RetryManager>, key: &PeerKey) {
    if let Some(mgr) = retries.get_mut(key) {
        mgr.last_attempt = Some(Instant::now() - Duration::from_secs(61));
    }
}

#[tokio::test]
async fn a_join_peer_that_refuses_its_first_dial_is_redialed_while_a_live_member_exists() {
    let a_socket = non_listening_socket();
    let a_addr = a_socket.local_addr().expect("A's address");
    let (b, b_table, b_addr) = serving_member("B", vec![a_addr]).await;
    let (c, c_table, _) = serving_member("C", vec![b_addr]).await;
    let held = |table: &ClusterState| table.read().keys().cloned().collect::<Vec<_>>();

    let mut retries = HashMap::new();
    let mut join = JoinState::new(1);

    let first = round_peer(&b, 0, &mut join, &retries).expect("B's first dial");
    assert_eq!(first.key, PeerKey::Join(0));
    let outcome = GossipController::dial_with_backoff(
        &mut retries,
        &first.key,
        || b.connect_to_peer(&first),
        || b.has_another_member(),
    )
    .await;
    assert!(matches!(outcome, DialOutcome::Failed { .. }), "{outcome:?}");
    b.seek(&mut join, &first, &outcome);
    assert!(join.unprobed.is_empty());
    assert_eq!(join.unjoined, HashSet::from([0]));

    let c_join = round_peer(&c, 0, &mut JoinState::new(1), &HashMap::new()).expect("C's join peer");
    c.connect_to_peer(&c_join).await.expect("B answers C");
    assert_eq!(held(&b_table), ["B", "C"]);

    let a_listener = a_socket.listen(128).expect("A starts listening");
    let (_, a_table, _) = serve_on_listener("A", a_listener, Vec::new()).await;

    back_off(&mut retries, PeerKey::Join(0));
    let during_backoff = round_peer(&b, 2, &mut join, &retries).expect("member during backoff");
    assert_eq!(during_backoff.key, PeerKey::Member("C".into()));

    expire_backoff(&mut retries, &PeerKey::Join(0));
    let mut b_dials = Vec::new();
    for round in 1..=4u64 {
        let peer = round_peer(&b, round, &mut join, &retries).expect("B's dial");
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &peer.key,
            || b.connect_to_peer(&peer),
            || b.has_another_member(),
        )
        .await;
        assert!(
            matches!(outcome, DialOutcome::Connected { live: true }),
            "{outcome:?}"
        );
        b.seek(&mut join, &peer, &outcome);
        b_dials.push(peer.key);
    }

    assert_eq!(b_dials[0], PeerKey::Member("C".into()));
    assert_eq!(b_dials[1], PeerKey::Join(0));
    assert!(
        b_dials[2..]
            .iter()
            .all(|key| matches!(key, PeerKey::Member(_))),
        "no join dial once A answered: {b_dials:?}"
    );
    assert!(join.unjoined.is_empty());
    assert_eq!(held(&a_table), ["A", "B", "C"]);
    assert_eq!(held(&b_table), ["A", "B", "C"]);

    let c_at_b = b_table.read()["C"].clone();
    b.connect_to_peer(&DialTarget::member(c_at_b))
        .await
        .expect("C answers B");
    assert_eq!(held(&c_table), ["A", "B", "C"]);
}

#[test]
fn unjoined_peers_skip_backoff_rotate_fairly_and_never_starve_live_members() {
    let (node, table, _) = controller_with_peer(at("C", 7));
    let mut retries = HashMap::new();
    let mut join = JoinState {
        unprobed: HashSet::new(),
        unjoined: HashSet::from([0, 1]),
        cursor: 0,
    };

    back_off(&mut retries, PeerKey::Join(0));
    back_off(&mut retries, PeerKey::Join(1));
    let while_all_backed_off: Vec<_> = (0..4u64)
        .map(|round| {
            round_peer(&node, round, &mut join, &retries)
                .expect("C")
                .key
        })
        .collect();
    assert_eq!(
        while_all_backed_off,
        vec![PeerKey::Member("C".into()); 4],
        "backed-off join peers never displace live member probes"
    );

    expire_backoff(&mut retries, &PeerKey::Join(1));
    let skip_first = round_peer(&node, 0, &mut join, &retries).expect("ready second seed");
    assert_eq!(skip_first.key, PeerKey::Join(1));
    assert_eq!(join.cursor, 0);

    expire_backoff(&mut retries, &PeerKey::Join(0));
    let rotation: Vec<_> = (0..6u64)
        .map(|round| {
            round_peer(&node, round, &mut join, &retries)
                .expect("peer")
                .key
        })
        .collect();
    assert_eq!(
        rotation,
        [
            PeerKey::Join(0),
            PeerKey::Member("C".into()),
            PeerKey::Join(1),
            PeerKey::Member("C".into()),
            PeerKey::Join(0),
            PeerKey::Member("C".into()),
        ],
        "ready unjoined peers rotate on even rounds while live members keep odd rounds"
    );

    table.write().insert("A".into(), at("A", 3));
    let _ = node.round_targets(&mut join);
    assert_eq!(join.unjoined, HashSet::from([1]));

    table.write().remove("A");
    table.write().remove("C");
    back_off(&mut retries, PeerKey::Join(0));
    expire_backoff(&mut retries, &PeerKey::Join(1));
    join.cursor = 0;
    let empty_pick = round_peer(&node, 0, &mut join, &retries).expect("ready seed on empty table");
    assert_eq!(empty_pick.key, PeerKey::Join(1));

    let gone = NodeState {
        status: NodeStatus::Down as i32,
        ..at("gone", 8)
    };
    let restart = BTreeMap::from([(gone.name.clone(), gone)]);
    back_off(&mut retries, PeerKey::Join(1));
    let fallback = node
        .peer_to_dial(&restart, 2, &mut join, &retries)
        .expect("restart fallback when all join peers back off");
    assert_eq!(fallback.key, PeerKey::Member("gone".into()));
}

#[tokio::test]
async fn a_join_peer_answering_leaving_stays_unjoined_while_a_live_member_exists() {
    let (_, a_table, a_addr) = serving_member("A", Vec::new()).await;
    a_table.write().get_mut("A").expect("A").status = NodeStatus::Leaving as i32;
    let (b, b_table, b_addr) = serving_member("B", vec![a_addr]).await;
    let (c, _, _) = serving_member("C", vec![b_addr]).await;

    let c_join = round_peer(&c, 0, &mut JoinState::new(1), &HashMap::new()).expect("C's join peer");
    c.connect_to_peer(&c_join).await.expect("B answers C");

    let mut retries = HashMap::new();
    let mut join = JoinState::new(1);
    let first = round_peer(&b, 0, &mut join, &retries).expect("first dial to leaving A");
    let outcome = GossipController::dial_with_backoff(
        &mut retries,
        &first.key,
        || b.connect_to_peer(&first),
        || b.has_another_member(),
    )
    .await;
    assert!(matches!(outcome, DialOutcome::Failed { .. }), "{outcome:?}");
    b.seek(&mut join, &first, &outcome);
    assert!(join.unprobed.is_empty());
    assert_eq!(join.unjoined, HashSet::from([0]));
    assert_eq!(b_table.read()["A"].status, NodeStatus::Leaving as i32);

    back_off(&mut retries, PeerKey::Join(0));
    assert_eq!(
        round_peer(&b, 2, &mut join, &retries).expect("C").key,
        PeerKey::Member("C".into())
    );

    a_table.write().get_mut("A").expect("A").status = NodeStatus::Alive as i32;
    expire_backoff(&mut retries, &PeerKey::Join(0));
    let retry = round_peer(&b, 2, &mut join, &retries).expect("retry A");
    assert_eq!(retry.key, PeerKey::Join(0));
    let outcome = GossipController::dial_with_backoff(
        &mut retries,
        &retry.key,
        || b.connect_to_peer(&retry),
        || b.has_another_member(),
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Connected { live: true }),
        "{outcome:?}"
    );
    b.seek(&mut join, &retry, &outcome);
    assert!(join.unjoined.is_empty());
    assert_eq!(b_table.read()["A"].status, NodeStatus::Alive as i32);
    assert_eq!(b_table.read()["A"].version, 2);
}

#[tokio::test]
async fn a_self_join_peer_is_not_retried_while_a_live_member_exists() {
    let (_, b_table, b_addr) = serving_member("B", Vec::new()).await;
    let b_self = GossipController::new(
        Arc::clone(&b_table),
        b_addr,
        "B",
        vec![b_addr],
        Dialer::new(None),
        Arc::default(),
    );
    let (c, _, _) = serving_member("C", vec![b_addr]).await;
    let c_join = round_peer(&c, 0, &mut JoinState::new(1), &HashMap::new()).expect("C's join peer");
    c.connect_to_peer(&c_join).await.expect("B answers C");

    let mut retries = HashMap::new();
    let mut join = JoinState::new(1);
    let first = round_peer(&b_self, 0, &mut join, &retries).expect("self join dial");
    assert_eq!(first.key, PeerKey::Join(0));
    let outcome = GossipController::dial_with_backoff(
        &mut retries,
        &first.key,
        || b_self.connect_to_peer(&first),
        || b_self.has_another_member(),
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::Connected { live: true }),
        "{outcome:?}"
    );
    b_self.seek(&mut join, &first, &outcome);
    assert!(join.unjoined.is_empty());
    for round in 1..=4u64 {
        assert_eq!(
            round_peer(&b_self, round, &mut join, &retries)
                .expect("C")
                .key,
            PeerKey::Member("C".into())
        );
    }
}

struct StubGossip {
    reply: super::NodeUpdate,
    arrived: Mutex<Option<oneshot::Sender<()>>>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
}

#[tonic::async_trait]
impl Gossip for StubGossip {
    type SyncStreamStream = std::pin::Pin<
        Box<
            dyn futures::Stream<Item = Result<super::StreamMessage, tonic::Status>>
                + Send
                + 'static,
        >,
    >;

    async fn ping_server(
        &self,
        _request: tonic::Request<GossipMessage>,
    ) -> Result<tonic::Response<super::NodeUpdate>, tonic::Status> {
        if let Some(tx) = self.arrived.lock().await.take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.release.lock().await.take() {
            let _ = rx.await;
        }
        Ok(tonic::Response::new(self.reply.clone()))
    }

    async fn sync_stream(
        &self,
        _request: tonic::Request<tonic::Streaming<super::StreamMessage>>,
    ) -> Result<tonic::Response<Self::SyncStreamStream>, tonic::Status> {
        Err(tonic::Status::unimplemented("stub"))
    }
}

async fn serve_stub_gossip(stub: StubGossip) -> SocketAddr {
    use crate::{service::gossip::gossip_server::GossipServer, tests::test_utils::bind_node};

    let (listener, addr) = bind_node().await;
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    #[expect(
        clippy::disallowed_methods,
        reason = "stub server runs in the background until the test runtime ends"
    )]
    tokio::spawn(async move {
        let service = GossipServer::new(stub)
            .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
            .send_compressed(tonic::codec::CompressionEncoding::Gzip);
        let _ = tonic::transport::Server::builder()
            .add_service(service)
            .serve_with_incoming(incoming)
            .await;
    });
    addr
}

#[tokio::test]
async fn a_leaving_restart_probe_does_not_retire_an_unjoined_join_peer() {
    use super::NodeUpdate;
    use crate::MemberTable;

    for relayed in [false, true] {
        let a_socket = non_listening_socket();
        let a_addr = a_socket.local_addr().expect("A's address");
        let (a_table, a_holder) = if relayed {
            (None, Some(a_socket))
        } else {
            let listener = a_socket.listen(128).expect("A listens");
            let (_, table, _) = serve_on_listener("A", listener, Vec::new()).await;
            table.write().get_mut("A").expect("A").status = NodeStatus::Leaving as i32;
            (Some(table), None)
        };

        let (b, b_table, b_addr) = serving_member("B", vec![a_addr]).await;
        let c_addr = if relayed {
            serve_stub_gossip(StubGossip {
                reply: NodeUpdate {
                    name: "A".into(),
                    address: a_addr.to_string(),
                    status: NodeStatus::Leaving as i32,
                },
                arrived: Mutex::new(None),
                release: Mutex::new(None),
            })
            .await
        } else {
            let (c, _, c_addr) = serving_member("C", vec![b_addr]).await;
            let c_join =
                round_peer(&c, 0, &mut JoinState::new(1), &HashMap::new()).expect("C join");
            c.connect_to_peer(&c_join).await.expect("B answers C");
            c_addr
        };
        if relayed {
            b_table.write().insert(
                "C".into(),
                NodeState {
                    address: c_addr.to_string(),
                    ..node("C")
                },
            );
        }

        let leave = NodeState {
            status: NodeStatus::Leaving as i32,
            version: 2,
            ..at("A", 1)
        };
        b_table.write().insert("A".into(), leave);
        let members = MemberTable::new(Arc::clone(&b_table), "B");
        members.pod_ready("A", a_addr.to_string());

        let mut retries = HashMap::new();
        let mut join = JoinState::new(1);
        let targets = b.round_targets(&mut join);
        assert_eq!(join.unjoined, HashSet::from([0]), "relayed={relayed}");
        let restart = DialTarget::member(targets["A"].clone());
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &restart.key,
            || b.connect_to_peer(&restart),
            || b.has_another_member(),
        )
        .await;
        assert!(
            matches!(outcome, DialOutcome::Connected { live: false }),
            "expected non-live Connected for Leaving restart reply (relayed={relayed}), got {outcome:?}"
        );
        b.seek(&mut join, &restart, &outcome);
        assert_eq!(
            join.unjoined,
            HashSet::from([0]),
            "a Leaving restart reply must not retire the join socket (relayed={relayed})"
        );

        members.pod_deleted("A");
        assert!(!b.probe_targets().contains_key("A"));

        let _a_live = if let Some(table) = a_table {
            table.write().get_mut("A").expect("A").status = NodeStatus::Alive as i32;
            table
        } else {
            let listener = a_holder
                .expect("A socket")
                .listen(128)
                .expect("A listens after restart");
            let (_, table, _) = serve_on_listener("A", listener, Vec::new()).await;
            table
        };

        let retry = round_peer(&b, 2, &mut join, &retries).expect("B retries A");
        assert_eq!(retry.key, PeerKey::Join(0), "relayed={relayed}");
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &retry.key,
            || b.connect_to_peer(&retry),
            || b.has_another_member(),
        )
        .await;
        assert!(
            matches!(outcome, DialOutcome::Connected { live: true }),
            "expected live Connected once A restarted (relayed={relayed}), got {outcome:?}"
        );
        b.seek(&mut join, &retry, &outcome);
        assert!(join.unjoined.is_empty(), "relayed={relayed}");
        assert_eq!(b_table.read()["A"].status, NodeStatus::Alive as i32);
    }
}

#[tokio::test]
async fn a_rejected_join_reply_for_a_name_live_elsewhere_does_not_retire_the_join_peer() {
    use super::NodeUpdate;

    for status in [NodeStatus::Leaving, NodeStatus::Alive] {
        let (arrived_tx, arrived_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let seed_addr = serve_stub_gossip(StubGossip {
            reply: NodeUpdate {
                name: "A".into(),
                address: "127.0.0.1:1".into(),
                status: status as i32,
            },
            arrived: Mutex::new(Some(arrived_tx)),
            release: Mutex::new(Some(release_rx)),
        })
        .await;
        let (b, b_table, b_addr) = serving_member("B", vec![seed_addr]).await;
        let (c, _, _) = serving_member("C", vec![b_addr]).await;
        let c_join = round_peer(&c, 0, &mut JoinState::new(1), &HashMap::new()).expect("C join");
        c.connect_to_peer(&c_join).await.expect("B answers C");

        let mut retries = HashMap::new();
        let mut join = JoinState::new(1);
        let peer = round_peer(&b, 0, &mut join, &retries).expect("join peer");
        let dial = GossipController::dial_with_backoff(
            &mut retries,
            &peer.key,
            || b.connect_to_peer(&peer),
            || b.has_another_member(),
        );
        tokio::pin!(dial);

        tokio::select! {
            _ = arrived_rx => {}
            outcome = &mut dial => panic!("dial finished before barrier: {outcome:?}"),
        }
        b_table.write().insert("A".into(), at("A", 7));
        let _ = release_tx.send(());

        let outcome = dial.await;
        match &outcome {
            DialOutcome::Failed { error, .. } => {
                assert!(
                    error
                        .to_string()
                        .contains(&format!("answered as A ({status:?}), not recorded live")),
                    "error must name the answering peer and its status: {error}"
                );
            }
            other => panic!("rejected {status:?} reply must fail and back off, got {other:?}"),
        }
        b.seek(&mut join, &peer, &outcome);
        assert_eq!(
            join.unjoined,
            HashSet::from([0]),
            "rejected {status:?} reply must keep the join socket unjoined"
        );
    }
}

#[tokio::test]
async fn a_self_reply_on_a_restart_probe_retires_the_join_peer_when_another_member_is_live() {
    use super::NodeUpdate;
    use crate::MemberTable;

    for relayed in [false, true] {
        let dead_holder = non_listening_socket();
        let (_, b_table, b_addr) = serving_member("B", Vec::new()).await;
        let stub_addr = serve_stub_gossip(StubGossip {
            reply: NodeUpdate {
                name: "B".into(),
                address: b_addr.to_string(),
                status: NodeStatus::Alive as i32,
            },
            arrived: Mutex::new(None),
            release: Mutex::new(None),
        })
        .await;
        let (join_addr, c_addr) = if relayed {
            (dead_holder.local_addr().expect("join socket"), stub_addr)
        } else {
            let (_, _, c_addr) = serving_member("C", Vec::new()).await;
            (stub_addr, c_addr)
        };
        let b = GossipController::new(
            Arc::clone(&b_table),
            b_addr,
            "B",
            vec![join_addr],
            Dialer::new(None),
            Arc::default(),
        );
        b_table.write().insert(
            "C".into(),
            NodeState {
                address: c_addr.to_string(),
                ..node("C")
            },
        );
        let leave = NodeState {
            status: NodeStatus::Leaving as i32,
            version: 2,
            ..at("gone", 1)
        };
        b_table.write().insert("gone".into(), leave);
        let members = MemberTable::new(Arc::clone(&b_table), "B");
        members.pod_ready("gone", join_addr.to_string());

        let mut retries = HashMap::new();
        let mut join = JoinState::new(1);
        let targets = b.round_targets(&mut join);
        assert_eq!(join.unjoined, HashSet::from([0]), "relayed={relayed}");
        let restart = DialTarget::member(targets["gone"].clone());
        let outcome = GossipController::dial_with_backoff(
            &mut retries,
            &restart.key,
            || b.connect_to_peer(&restart),
            || b.has_another_member(),
        )
        .await;
        assert!(
            matches!(outcome, DialOutcome::Connected { live: true }),
            "Alive self reply with live member C must return live=true (relayed={relayed}), got {outcome:?}"
        );
        b.seek(&mut join, &restart, &outcome);
        assert!(
            join.unjoined.is_empty(),
            "self reply must retire the join socket while C is live (relayed={relayed})"
        );

        members.pod_deleted("gone");
        assert_eq!(
            round_peer(&b, 2, &mut join, &retries).expect("C").key,
            PeerKey::Member("C".into()),
            "relayed={relayed}"
        );
        drop(dead_holder);
    }
}

#[tokio::test]
async fn a_stale_self_reply_after_pod_deletion_does_not_retire_an_unjoined_join_peer() {
    use super::NodeUpdate;
    use crate::MemberTable;

    for relayed in [false, true] {
        let dead_holder = non_listening_socket();
        let (_, b_table, b_addr) = serving_member("B", Vec::new()).await;
        let (arrived_tx, arrived_rx) = oneshot::channel();
        let (release_tx, release_rx) = oneshot::channel();
        let stub_addr = serve_stub_gossip(StubGossip {
            reply: NodeUpdate {
                name: "B".into(),
                address: b_addr.to_string(),
                status: NodeStatus::Alive as i32,
            },
            arrived: Mutex::new(Some(arrived_tx)),
            release: Mutex::new(Some(release_rx)),
        })
        .await;
        let (join_addr, c_addr) = if relayed {
            (dead_holder.local_addr().expect("join socket"), stub_addr)
        } else {
            let (_, _, c_addr) = serving_member("C", Vec::new()).await;
            (stub_addr, c_addr)
        };
        let b = GossipController::new(
            Arc::clone(&b_table),
            b_addr,
            "B",
            vec![join_addr],
            Dialer::new(None),
            Arc::default(),
        );
        b_table.write().insert(
            "C".into(),
            NodeState {
                address: c_addr.to_string(),
                ..node("C")
            },
        );
        let leave = NodeState {
            status: NodeStatus::Leaving as i32,
            version: 2,
            ..at("gone", 1)
        };
        b_table.write().insert("gone".into(), leave);
        let members = MemberTable::new(Arc::clone(&b_table), "B");
        members.pod_ready("gone", join_addr.to_string());

        let mut retries = HashMap::new();
        let mut join = JoinState::new(1);
        let targets = b.round_targets(&mut join);
        assert_eq!(join.unjoined, HashSet::from([0]), "relayed={relayed}");
        let restart = DialTarget::member(targets["gone"].clone());
        let outcome = {
            let dial = GossipController::dial_with_backoff(
                &mut retries,
                &restart.key,
                || b.connect_to_peer(&restart),
                || b.has_another_member(),
            );
            tokio::pin!(dial);

            tokio::select! {
                _ = arrived_rx => {}
                outcome = &mut dial => panic!("dial finished before barrier (relayed={relayed}): {outcome:?}"),
            }
            members.pod_deleted("gone");
            let _ = release_tx.send(());

            dial.await
        };
        assert!(
            matches!(outcome, DialOutcome::Connected { live: false }),
            "stale self reply after pod deletion must return live=false (relayed={relayed}), got {outcome:?}"
        );
        b.seek(&mut join, &restart, &outcome);
        assert_eq!(
            join.unjoined,
            HashSet::from([0]),
            "stale self reply must keep the join socket unjoined (relayed={relayed})"
        );
        assert_eq!(
            round_peer(&b, 2, &mut join, &retries)
                .expect("B retries join peer")
                .key,
            PeerKey::Join(0),
            "relayed={relayed}"
        );
        drop(dead_holder);
    }
}
