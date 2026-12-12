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

use super::{
    is_join_peer, join_peer_name, ClusterState, DialOutcome, Dialer, GossipController, NodeState,
    NodeStatus, Probe, RetryManager, INIT_PEER_NAME,
};

/// A watch's ready pod `name` at `address`, written as the rule lets it.
fn ready_pod(state: &RwLock<BTreeMap<String, NodeState>>, name: &str, address: &str) -> bool {
    let address = address.to_string();
    let pod = crate::service::Write::Ready { name, address };
    crate::service::write_member(&mut state.write(), "self", pod).is_some()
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

/// A connect that answers or refuses, counting its calls.
fn connect(
    calls: &Arc<AtomicUsize>,
    answer: bool,
) -> impl FnOnce(NodeState) -> std::future::Ready<anyhow::Result<()>> {
    let calls = Arc::clone(calls);
    move |_| {
        calls.fetch_add(1, Ordering::Relaxed);
        std::future::ready(if answer {
            Ok(())
        } else {
            Err(anyhow::anyhow!("refused"))
        })
    }
}

/// A member answering resets its retry state; a failure records the
/// attempt and backs off; a dial inside that backoff runs no connect at
/// all; the backoff over, the next dial runs and its success starts the
/// peer afresh.
#[tokio::test]
async fn a_dial_connects_fails_or_backs_off_and_the_retry_state_follows() {
    let mut retry_managers: HashMap<String, RetryManager> = HashMap::new();
    let peer = node("peer-a");
    let calls = Arc::new(AtomicUsize::new(0));
    let member_present = || true;

    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer,
        connect(&calls, true),
        member_present,
    )
    .await;
    assert!(matches!(outcome, DialOutcome::Connected), "{outcome:?}");
    assert_eq!(retry_managers["peer-a"].attempt_count(), 0);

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
    assert_eq!(retry_managers["peer-a"].attempt_count(), 1);

    retry_managers.get_mut("peer-a").unwrap().last_attempt =
        Some(Instant::now() - Duration::from_secs(2));
    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer,
        connect(&calls, true),
        member_present,
    )
    .await;
    assert!(matches!(outcome, DialOutcome::Connected), "{outcome:?}");
    assert_eq!(calls.load(Ordering::Relaxed), 3);
    assert_eq!(retry_managers["peer-a"].attempt_count(), 0);
    assert!(retry_managers["peer-a"].should_retry());
}

/// The join peer answering with nobody else in the table counts as an
/// attempt (the next dial waits out the backoff); answering with a
/// member in the table is a connection like any other.
#[tokio::test]
async fn the_join_peer_answering_alone_records_an_attempt() {
    let mut retry_managers: HashMap<String, RetryManager> = HashMap::new();
    let join_peer = node(INIT_PEER_NAME);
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
    assert_eq!(retry_managers[INIT_PEER_NAME].attempt_count(), 1);
    assert!(!retry_managers[INIT_PEER_NAME].should_retry());

    retry_managers.get_mut(INIT_PEER_NAME).unwrap().last_attempt =
        Some(Instant::now() - Duration::from_secs(2));
    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &join_peer,
        connect(&calls, true),
        || true,
    )
    .await;
    assert!(matches!(outcome, DialOutcome::Connected), "{outcome:?}");
    assert_eq!(retry_managers[INIT_PEER_NAME].attempt_count(), 0);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

/// Every configured join peer is a join peer: the second entry's
/// placeholder answering alone records an attempt as the first's does,
/// under a retry state of its own.
#[tokio::test]
async fn every_join_peer_is_dialed_under_its_own_retry_state() {
    assert_eq!(join_peer_name(0), INIT_PEER_NAME);
    assert_eq!(join_peer_name(2), "init_peer_2");
    assert!(is_join_peer(INIT_PEER_NAME) && is_join_peer("init_peer_1"));
    assert!(!is_join_peer("init_peerless") && !is_join_peer("peer-a"));

    let mut retry_managers: HashMap<String, RetryManager> = HashMap::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let second = node(&join_peer_name(1));
    let outcome = GossipController::dial_with_backoff(
        &mut retry_managers,
        &second,
        connect(&calls, true),
        || false,
    )
    .await;
    assert!(
        matches!(outcome, DialOutcome::JoinPeerAlone { .. }),
        "{outcome:?}"
    );
    assert_eq!(retry_managers["init_peer_1"].attempt_count(), 1);
    assert!(
        !retry_managers.contains_key(INIT_PEER_NAME),
        "the first join peer's retry state is untouched"
    );
}

/// While the table holds nobody to probe, the rounds dial the configured
/// join peers in turn, each under its placeholder; a member in the table
/// takes precedence over all of them.
#[test]
fn the_rounds_dial_the_join_peers_in_turn_while_the_table_is_empty() {
    let seeds: Vec<SocketAddr> = vec![
        "127.0.0.1:1".parse().unwrap(),
        "127.0.0.1:2".parse().unwrap(),
        "127.0.0.1:3".parse().unwrap(),
    ];
    let state = Arc::new(RwLock::new(BTreeMap::new()));
    let controller = GossipController::new(
        state,
        "127.0.0.1:9".parse().unwrap(),
        "self",
        seeds.clone(),
        Dialer::new(None),
        Arc::default(),
    );
    let nobody = BTreeMap::new();

    let dialed: Vec<(String, String)> = (0..6)
        .map(|round| {
            let peer = controller
                .peer_to_dial(&nobody, round)
                .expect("a join peer to dial");
            (peer.name, peer.address)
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

    let members = BTreeMap::from([("peer-a".to_string(), node("peer-a"))]);
    let peer = controller.peer_to_dial(&members, 0).expect("a member");
    assert_eq!(peer.name, "peer-a", "a member in the table comes first");

    let alone = GossipController::new(
        Arc::new(RwLock::new(BTreeMap::new())),
        "127.0.0.1:9".parse().unwrap(),
        "self",
        Vec::new(),
        Dialer::new(None),
        Arc::default(),
    );
    assert!(
        alone.peer_to_dial(&nobody, 0).is_none(),
        "no join peer configured, nobody to dial"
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
        .peer_to_dial(&controller.probe_targets(), 0)
        .expect("join peer");
    assert_eq!(seed.name, own.name);
    let probe = Probe::start(&seed, &state.read());
    let reply = NodeUpdate {
        name: "member".into(),
        address: seed.address.clone(),
        status: NodeStatus::Alive as i32,
    };
    GossipController::record_in_table(&state, &own.name, &probe, &reply).expect("join reply");
    assert_eq!(state.read()[&own.name], own);
    assert_eq!(state.read()["member"].address, reply.address);
    assert!(controller.has_another_member());
}

/// A node has sought its peers once the first dial of every join peer has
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
    type Dial = (&'static str, fn() -> DialOutcome);
    type Case<'a> = (&'a str, usize, &'a [&'a str], &'a [Dial], [bool; 2]);
    let cases: [Case<'_>; 5] = [
        (
            "answered",
            1,
            &[],
            &[("init_peer", answered), ("init_peer", answered)],
            [true; 2],
        ),
        (
            "refused",
            1,
            &[],
            &[("init_peer", refused), ("init_peer", refused)],
            [true; 2],
        ),
        (
            "the first of two answered",
            2,
            &[],
            &[("init_peer", answered), ("init_peer_1", waiting)],
            [false; 2],
        ),
        (
            "the second of two refused",
            2,
            &[],
            &[("init_peer", answered), ("init_peer_1", refused)],
            [false, true],
        ),
        (
            "a member in the table",
            2,
            &["peer-a"],
            &[("peer-a", answered), ("peer-a", waiting)],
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
        let mut unprobed: HashSet<String> = (0..join_peers).map(join_peer_name).collect();
        let after: Vec<bool> = dials
            .iter()
            .map(|(peer, outcome)| {
                controller.seek(&mut unprobed, peer, &outcome());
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

/// Two failures in a row double the wait, and each peer keeps its own
/// retry state.
#[tokio::test]
async fn repeated_failures_lengthen_the_wait_per_peer() {
    let mut retry_managers: HashMap<String, RetryManager> = HashMap::new();
    let peer_a = node("peer-a");
    let peer_b = node("peer-b");
    let calls = Arc::new(AtomicUsize::new(0));

    GossipController::dial_with_backoff(
        &mut retry_managers,
        &peer_a,
        connect(&calls, false),
        || true,
    )
    .await;
    retry_managers.get_mut("peer-a").unwrap().last_attempt =
        Some(Instant::now() - Duration::from_secs(5));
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
    assert!(matches!(outcome, DialOutcome::Connected), "{outcome:?}");
    assert_eq!(retry_managers["peer-b"].attempt_count(), 0);
    assert_eq!(retry_managers["peer-a"].attempt_count(), 2);
}

/// Even a different status and address in a reply cannot change this node's entry.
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
        let probe = Probe::start(&own, &state.read());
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

/// The answering member takes ownership of the discovery entry.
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
    let probe = Probe::start(&pod, &state.read());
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
    let probe = Probe::start(&probed, &state.read());
    GossipController::record_in_table(&state, "self", &probe, &answer("r1"));
    let status = |name: &str| state.read()[name].status;
    assert_eq!(status("r1"), NodeStatus::Alive as i32, "its own name");
    ready_pod(&state, "r2", "127.0.0.1:1");
    let pod = state.read()["r2"].clone();
    let alias = Probe::start(&pod, &state.read());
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
        let probe = Probe::start(&peer, &state.read());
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

/// A member can replace the probed entry at the same version before retirement.
#[test]
fn a_retirement_leaves_a_members_word_that_replaced_the_probed_entry() {
    use super::NodeUpdate;

    let state = Arc::new(RwLock::new(BTreeMap::new()));
    ready_pod(&state, "r1", "127.0.0.1:1");
    let probed = state.read()["r1"].clone();
    let probe = Probe::start(&probed, &state.read());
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

/// A live member keeps its alias retired until the watch reports a new socket.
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
    let probe = Probe::start(&probed, &state.read());
    GossipController::record_in_table(&state, "self", &probe, &answer);
    assert!(!ready_pod(&state, "r1", "127.0.0.1:1"));
    assert_eq!(state.read()["r1"].status, NodeStatus::Down as i32);
    assert!(ready_pod(&state, "r1", "127.0.0.1:3"));
    assert_eq!(state.read()["r1"].status, NodeStatus::Alive as i32);
}

/// A failed probe writes its verdict only over the entry it read: a leave
/// the table took while the probe ran stands, and an entry that did not
/// move turns `Suspected` one version past the one read.
#[tokio::test]
async fn a_failed_probe_writes_its_verdict_only_over_the_entry_it_read() {
    use crate::gossip_service::GossipService;

    // This node's own server takes the verdict the probe broadcasts to
    // every member it holds `Alive`, this node among them.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind this node");
    let addr = listener.local_addr().expect("the address of this node");
    let own = NodeState {
        address: addr.to_string(),
        ..node("self")
    };
    let state = Arc::new(RwLock::new(BTreeMap::from([("self".to_string(), own)])));
    let server = GossipService::new(Arc::clone(&state), addr, addr, "self")
        .prepare(Some(listener))
        .await
        .expect("this node's server");
    #[expect(
        clippy::disallowed_methods,
        reason = "this node's server answers for the duration of the case"
    )]
    let served = tokio::spawn(server.serve(std::future::pending::<()>()));
    let controller = GossipController::new(
        Arc::clone(&state),
        addr,
        "self",
        Vec::new(),
        Dialer::new(None),
        Arc::default(),
    );
    let probe = |read: NodeState| {
        let probed = controller.connect_to_peer(read);
        async move {
            tokio::time::timeout(Duration::from_secs(30), probed)
                .await
                .expect("the probe ends")
        }
    };

    // The round read the member `Alive` at version 1 and its leave came in
    // while the probe ran; nothing answers at the member's address.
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

    // The entry the probe read still stands: the verdict lands on it.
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
    served.abort();
}

/// A matching failed probe advances `Init` and `Alive` to `Suspected` and
/// `Suspected` to `Down`, each one version up, and emits no verdict when the
/// entry is already `Down` or `Leaving` or has moved since the probe read it.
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

/// A failed probe of a peer whose table entry is `Leaving` or `Down` leaves
/// that entry untouched instead of broadcasting `Suspected` at a higher
/// version, while a live peer still steps `Alive -> Suspected -> Down` and
/// stays `Down` on further failed probes.
#[tokio::test]
async fn a_failed_probe_leaves_a_leaving_or_down_member_as_it_stands() {
    use std::net::Ipv4Addr;

    use tokio::{net::TcpSocket, sync::oneshot};

    use crate::{
        gossip_service::GossipService,
        tests::test_utils::{bind_node, wait_for},
    };

    // Hold a bound, non-listening port so dials fail immediately with
    // ConnectionRefused and no concurrent test can claim the address.
    let dead_socket = TcpSocket::new_v4().unwrap();
    dead_socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .unwrap();
    let dead_addr = dead_socket.local_addr().unwrap();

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

    // A peer held Leaving stays Leaving whether the probe read Alive or Leaving.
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
            controller.connect_to_peer(probed).await.is_err(),
            "probing a non-listening port while Leaving must fail"
        );
        let entry = state.read()["peer-a"].clone();
        assert_eq!(
            (entry.status, entry.version),
            (NodeStatus::Leaving as i32, 2),
            "failed probe must not overwrite Leaving with Suspected"
        );
    }

    // An Alive peer steps Alive -> Suspected -> Down and never regresses from Down.
    state
        .write()
        .insert("peer-a".to_string(), peer_alive.clone());
    assert!(
        controller
            .connect_to_peer(peer_alive.clone())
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
        controller.connect_to_peer(suspected).await.is_err(),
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
            controller.connect_to_peer(probed).await.is_err(),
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
        let probe = Probe::start(&targets["r1"], &state.read());
        let draining = NodeUpdate {
            name: leave.name.clone(),
            address: address.to_owned(),
            status: NodeStatus::Leaving as i32,
        };
        assert!(GossipController::record_in_table(&state, "self", &probe, &draining).is_none());
        assert_eq!(controller.probe_targets(), targets, "retry after a leave");
        let peers = [0, 1, 2, 3].map(|round| {
            controller
                .peer_to_dial(&targets, round)
                .expect("a peer")
                .name
        });
        assert_eq!(peers, ["init_peer", "r1", "init_peer_1", "r1"]);
        let sent = Probe::state_sync(&state.read(), "self");
        assert_eq!(sent.nodes, [leave.clone(), own.clone()]);
        assert!(!controller.has_another_member());
        members.pod_not_ready("r1");
        assert!(controller.probe_targets().is_empty());
        assert!(!Probe::can_relay(&state.read(), "self", &targets["r1"]));
        members.pod_ready("r1", address.to_string());
        members.pod_deleted("r1");
        assert_eq!(state.read()["r1"], leave);
        assert!(controller.probe_targets().is_empty());
        assert!(!Probe::can_relay(&state.read(), "self", &targets["r1"]));
    }
    members.pod_ready("r1", leave.address.clone());
    let (_, leaving) = write_member(&mut state.write(), "self", Write::Leave).expect("own leave");
    assert_eq!(leaving.metadata, own.metadata, "no local sockets broadcast");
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
    let probe = Probe::start(&pod, &state.read());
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
    assert_eq!(
        controller
            .peer_to_dial(&targets, 0)
            .expect("join peer")
            .name,
        "init_peer"
    );
    assert_eq!(controller.peer_to_dial(&targets, 1), Some(alias.clone()));
    let retry = Probe::start(&targets["pod"], &state.read());
    assert!(GossipController::record_relayed_answer(
        &state, "self", &retry, "relay", &reply,
    ));
    assert_eq!(state.read()["member"].status, NodeStatus::Alive as i32);
    assert_eq!(state.read()["pod"], alias);
    assert_eq!(state.read()["self"], own);
}

#[tokio::test]
async fn a_failed_restart_probe_expires_only_the_socket_it_tried() {
    use std::net::Ipv4Addr;

    use tokio::net::TcpSocket;

    use super::{write_member, NodeUpdate, Write};

    let closed = || {
        let socket = TcpSocket::new_v4().expect("TCP socket");
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("bind");
        socket
    };
    let pod = closed();
    let peer = closed();
    let pod_address = pod.local_addr().expect("pod address").to_string();
    let advertised = peer.local_addr().expect("advertised address").to_string();
    let leave = NodeState {
        status: NodeStatus::Leaving as i32,
        version: 2,
        ..node("r1")
    };
    for watch_first in [true, false] {
        let (controller, state, own) = controller_with_peer(leave.clone());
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
        let fallback = NodeState {
            address: advertised.clone(),
            ..leave.clone()
        };
        assert!(Probe::can_relay(&state.read(), "self", &fallback));
        for address in [&pod_address, &advertised] {
            let target = controller.probe_targets()["r1"].clone();
            assert_eq!(&target.address, address);
            assert!(controller.connect_to_peer(target.clone()).await.is_err());
            assert!(!Probe::can_relay(&state.read(), "self", &target));
            assert_eq!(state.read()["r1"], leave);
        }
        assert!(controller.probe_targets().is_empty());
        assert_eq!(state.read()["self"], own);
        report();
        let targets = controller.probe_targets();
        let probe = Probe::start(&targets["r1"], &state.read());
        let answer = NodeUpdate {
            name: "r1".into(),
            address: advertised.clone(),
            status: NodeStatus::Alive as i32,
        };
        let member = GossipController::record_in_table(&state, "self", &probe, &answer)
            .expect("a new report allows another probe");
        assert_eq!(member.address, advertised);
        assert_eq!(state.read()["self"], own);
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
    let probe = Probe::start(&targets["r1"], &state.read());
    let reply = NodeUpdate {
        name: "replacement".into(),
        address,
        status: NodeStatus::Alive as i32,
    };
    GossipController::record_in_table(&state, "self", &probe, &reply);
    assert_eq!(state.read()["r1"], leave);
    assert_eq!(state.read()["self"], own);
    let targets = controller.probe_targets();
    assert_eq!(targets.len(), 1);
    assert_eq!(targets["replacement"].address, reply.address);

    let address = "127.0.0.1:5".to_string();
    members.pod_ready("r1", address.clone());
    let targets = controller.probe_targets();
    let pending = Probe::start(&targets["r1"], &state.read());
    let probe = Probe::start(&targets["r1"], &state.read());
    let reply = NodeUpdate {
        name: "r1".into(),
        address,
        status: NodeStatus::Alive as i32,
    };
    let restored = GossipController::record_in_table(&state, "self", &probe, &reply)
        .expect("the same name at a new socket");
    assert_eq!(restored.address, reply.address);
    assert_eq!(restored.status, NodeStatus::Alive as i32);
    assert_eq!(state.read()["self"], own);

    let next = NodeState {
        version: restored.version + 1,
        status: NodeStatus::Leaving as i32,
        ..restored
    };
    write_member(&mut state.write(), "self", Write::Peer(next.clone()));
    members.pod_ready("r1", next.address.clone());
    let late = NodeUpdate {
        name: "other".into(),
        ..reply
    };
    GossipController::record_in_table(&state, "self", &pending, &late);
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
        ("r1", &[leave, ready], &[NotReady], Leaving, 2, None),
        ("r1", &[leave, ready], &[Deleted], Leaving, 2, None),
        ("r1", &[leave, ready], &[next], Leaving, 4, Some(X)),
        ("r1", &[next, ready], &[leave, next], Alive, 5, None),
        ("r1", &[leave, Report(X)], &[moved], Leaving, 2, Some(Y)),
        ("r1", &[leave, Report(X)], &[Report(Y)], Leaving, 2, Some(Y)),
        ("r1", &[leave, ready], &[Report(Y)], Alive, 3, None),
        ("pod", &[ready], &[leave], Leaving, 2, Some(X)),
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
                            members.pod_not_ready(target);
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
            let pending = Probe::start(&targets[target], &state.read());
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
                    let fresh = Probe::start(target, &state.read());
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
            assert_eq!(state.read()["self"], own, "{case}");
        }
    }
}
