use std::{future, sync::Arc};

use tokio::sync::watch;

use super::{
    answer, confirm, entry, gossip, table, watched_pod, write_member, GossipController,
    GossipService, MemberTable, NodeState, NodeStatus, PodChange, Probe, Write, ELSEWHERE, OWN,
    POD,
};
use crate::{dialer::Dialer, tests::test_utils::bind_node};

#[test]
fn a_displaced_socket_stays_retired_until_a_new_uid_or_address() {
    use NodeStatus::{Alive, Down};
    use PodChange::{Deleted, NotReady, Ready, Replaced};

    let blue = "blue/r1";
    let green = "green/r1";
    for (bound, before, version, mark) in [
        (true, Ready(POD), 1, Some("")),
        (true, Ready(POD), 9, Some("")),
        (true, Ready(POD), 9, None),
        (false, Ready(POD), 1, Some("")),
        (false, Ready(POD), 9, None),
        (false, NotReady, 1, Some("")),
        (false, NotReady, 9, None),
    ] {
        for change in [Deleted, Replaced, Ready(ELSEWHERE)] {
            let (state, members, old) = watched_pod(blue);
            gossip(&state, "m").merge_state(vec![entry("r1", POD, Alive, None)]);
            let pending = Probe::start(&old, &state.read(), "m");
            if bound {
                confirm(&state, &old, "r1", POD);
            }
            before.apply(&members, blue);
            let (_, new) = members.pod_ready(green, POD.into()).expect("new pod");
            let current = confirm(&state, &new, "r1", POD);
            let late = answer("r1", POD, Alive);
            assert!(GossipController::record_in_table(&state, "m", &pending, &late).is_none());
            let delayed = NodeState {
                version,
                ..entry(blue, POD, Alive, mark)
            };
            gossip(&state, "m").merge_state(vec![delayed]);
            let case = format!("bound={bound}, {before:?}, v{version}, {mark:?}, {change:?}");
            assert!(!Probe::can_relay(&state.read(), "m", &old), "{case}");
            for relist in [Ready(POD), NotReady, Ready(POD)] {
                relist.apply(&members, blue);
                assert_eq!(state.read()[blue].status(), Down, "{case}");
                assert!(!Probe::can_relay(&state.read(), "m", &old), "{case}");
            }
            change.apply(&members, blue);
            assert_eq!(state.read()["r1"], current, "{case}");
            if matches!(change, Deleted | Replaced) {
                members.pod_ready(blue, POD.into());
            }
            let replacement = state.read()[blue].clone();
            assert!(Probe::can_relay(&state.read(), "m", &replacement), "{case}");
            confirm(&state, &replacement, "r1", ELSEWHERE);
            members.pod_deleted(green);
            assert_eq!(state.read()["r1"].status(), Alive, "{case}");
            members.pod_deleted(blue);
            assert_eq!(state.read()["r1"].status(), Down, "{case}");
            assert!(state.read()["m"].metadata.is_empty(), "{case}");
        }
    }
}

#[test]
fn a_bare_reply_keeps_the_link_to_the_pod_at_the_dialled_socket() {
    use NodeStatus::{Alive, Down, Leaving};

    let advertised = "10.1.0.3:7100";
    for (socket, expected) in [(POD, Down), (ELSEWHERE, Alive)] {
        for status in [Alive, Leaving] {
            let (state, members, _) = watched_pod("blue/r1");
            let service = gossip(&state, "m");
            let target = entry("r1", socket, status, None);
            service.merge_state(vec![target.clone()]);
            if status == Leaving {
                service.merge_state(vec![entry("r1", socket, Alive, None)]);
            }
            assert!(Probe::can_relay(&state.read(), "m", &target));
            confirm(&state, &target, "r1", advertised);
            let sent = Probe::state_sync(&state.read(), "m");
            let own = sent
                .nodes
                .iter()
                .find(|node| node.name == "m")
                .expect("self");
            assert!(own.metadata.is_empty());
            members.pod_deleted("blue/r1");
            let held = state.read();
            assert_eq!(held["r1"].status(), expected, "{socket}, {status:?}");
            assert_eq!(held["r1"].address, advertised);
            assert!(held["m"].metadata.is_empty());
        }
    }
}

#[test]
fn an_unavailable_namesake_cannot_take_a_ready_pods_socket() {
    use NodeStatus::{Alive, Suspected};

    for ready_first in [false, true] {
        let state = table(&[&entry("m", OWN, Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        if ready_first {
            members.pod_ready("blue/r1", POD.into());
        }
        members.pod_unavailable("green/r1", Some(POD.into()), false);
        if !ready_first {
            members.pod_ready("blue/r1", POD.into());
        }
        let word = entry("r1", POD, Alive, None);
        let service = gossip(&state, "m");
        service.merge_state(vec![word.clone()]);
        let pending = Probe::start(&word, &state.read(), "m");
        for mark in [Some(""), None] {
            let stale = entry("green/r1", POD, Alive, mark);
            service.merge_state(vec![stale.clone()]);
            assert!(
                !Probe::can_relay(&state.read(), "m", &stale),
                "Ready first={ready_first}, {mark:?}"
            );
        }
        members.pod_terminating("green/r1");
        members.pod_deleted("green/r1");
        assert_eq!(state.read()["r1"], word);
        members.pod_not_ready("blue/r1");
        assert_eq!(state.read()["r1"].status(), Suspected);
        let late = answer("r1", POD, Alive);
        assert!(GossipController::record_in_table(&state, "m", &pending, &late).is_none());
    }
}

#[test]
fn a_bare_probe_before_binding_follows_only_the_matching_watch_socket() {
    use NodeStatus::{Alive, Suspected};
    use PodChange::{NotReady, Ready, Replaced};

    for (socket, change, accepts) in [
        (POD, NotReady, false),
        (POD, Ready(ELSEWHERE), false),
        (POD, Replaced, false),
        (POD, Ready(POD), true),
        (ELSEWHERE, NotReady, true),
        (ELSEWHERE, Replaced, true),
    ] {
        let (state, members, _) = watched_pod("blue/r1");
        let bare = entry("r1", socket, Alive, None);
        gossip(&state, "m").merge_state(vec![bare.clone()]);
        let probe = Probe::start(&bare, &state.read(), "m");
        change.apply(&members, "blue/r1");
        if matches!(change, Replaced) {
            members.pod_ready("blue/r1", POD.into());
        }
        let held = state.read()["r1"].clone();
        let reply = answer("r1", socket, Alive);
        let recorded = GossipController::record_in_table(&state, "m", &probe, &reply);
        assert_eq!(recorded.is_some(), accepts, "{socket}, {change:?}");
        assert_eq!(state.read()["r1"], held);
        if socket == POD && matches!(change, NotReady) {
            assert_eq!(held.status(), Suspected);
            assert_eq!(confirm(&state, &held, "r1", socket).status(), Alive);
        }
    }
}

#[test]
fn a_bare_reply_transfers_the_member_to_the_pod_at_the_dialled_socket() {
    use NodeStatus::{Alive, Down};
    use PodChange::{Deleted, NotReady, Ready, Replaced, Terminating};

    for (during, accepted) in [
        (Ready(ELSEWHERE), true),
        (Ready(POD), false),
        (Deleted, false),
        (Replaced, false),
    ] {
        for (before, version, advertised) in [
            (Terminating, 1, POD),
            (Terminating, 1, "10.1.0.3:7100"),
            (Terminating, 5, POD),
            (NotReady, 5, POD),
        ] {
            let (state, members, blue) = watched_pod("blue/r1");
            confirm(&state, &blue, "r1", POD);
            before.apply(&members, "blue/r1");
            members.pod_ready("green/r1", ELSEWHERE.into());
            gossip(&state, "m").merge_state(vec![NodeState {
                version,
                ..entry("r1", ELSEWHERE, Alive, None)
            }]);
            let target = NodeState {
                address: ELSEWHERE.into(),
                ..state.read()["r1"].clone()
            };
            let case = format!("{before:?}, v{version}, {advertised}, {during:?}");
            assert_eq!(target.status(), if version == 1 { Down } else { Alive });
            assert!(Probe::can_relay(&state.read(), "m", &target), "{case}");
            let pending = Probe::start(&target, &state.read(), "m");
            during.apply(&members, "green/r1");
            if matches!(during, Deleted | Replaced) {
                members.pod_ready("green/r1", ELSEWHERE.into());
            }
            let held = state.read()["r1"].clone();
            let reply = answer("r1", advertised, Alive);
            let result = GossipController::record_in_table(&state, "m", &pending, &reply);
            assert_eq!(result.is_some(), accepted, "{case}");
            if let Some(current) = result {
                confirm(&state, &current, "r1", advertised);
                members.pod_deleted("blue/r1");
                assert_eq!(state.read()["r1"], current, "{case}");
                members.pod_deleted("green/r1");
                assert_eq!(state.read()["r1"].status(), Down, "{case}");
            } else {
                assert_eq!(state.read()["r1"], held, "{case}");
            }
        }
    }
}

#[test]
fn a_restart_at_a_namesakes_socket_follows_only_that_pods_withdrawal() {
    use NodeStatus::{Alive, Down};

    for (socket, removed, accepted) in [
        (POD, "blue/r1", true),
        (POD, "green/r1", false),
        (ELSEWHERE, "blue/r1", true),
        (ELSEWHERE, "green/r1", false),
    ] {
        let (state, members, blue) = watched_pod("blue/r1");
        confirm(&state, &blue, "r1", POD);
        members.pod_terminating("blue/r1");
        members.pod_ready("green/r1", socket.into());
        let report = NodeState {
            version: 1,
            ..entry("r1", socket, Alive, None)
        };
        gossip(&state, "m").merge_state(vec![report]);
        let target = NodeState {
            address: socket.into(),
            ..state.read()["r1"].clone()
        };
        assert_eq!(target.status(), Down);
        assert!(Probe::can_relay(&state.read(), "m", &target));
        let probe = Probe::start(&target, &state.read(), "m");
        members.pod_deleted(removed);
        let reply = answer("r1", socket, Alive);
        let result = GossipController::record_in_table(&state, "m", &probe, &reply);
        assert_eq!(result.is_some(), accepted, "{socket}, removed {removed}");
    }
}

#[test]
fn a_join_checks_the_answering_name_at_the_socket_it_dialled() {
    use NodeStatus::{Alive, Down, Leaving, Suspected};
    use PodChange::{Deleted, NotReadyAt, Replaced, Terminating};

    let advertised = "10.1.0.3:7100";
    for (socket, change, replacement, accepted) in [
        (POD, Replaced, Some(ELSEWHERE), false),
        (POD, Replaced, Some(POD), false),
        (POD, Deleted, None, false),
        (POD, Terminating, None, false),
        (POD, NotReadyAt(ELSEWHERE), None, false),
        (POD, NotReadyAt(POD), None, true),
        (ELSEWHERE, Deleted, None, true),
    ] {
        for (pod, name, status) in [
            ("blue/r1", "r1", Alive),
            ("blue/r1", "r1", Leaving),
            ("blue/r1", "gateway", Alive),
            ("r1", "gateway", Alive),
        ] {
            let state = table(&[&entry("m", OWN, Alive, None)]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            NotReadyAt(POD).apply(&members, pod);
            let seed = entry("init_peer", socket, Suspected, None);
            let probe = Probe::join(&seed, &state.read());
            change.apply(&members, pod);
            if let Some(address) = replacement {
                members.pod_ready(pod, address.into());
            }
            let reply = answer(name, advertised, status);
            let result = GossipController::record_in_table(&state, "m", &probe, &reply);
            let case =
                format!("{pod} as {name}, {socket}, {change:?}, {replacement:?}, {status:?}");
            assert_eq!(result.is_some(), accepted, "{case}");
            assert_eq!(state.read().contains_key(name), accepted, "{case}");
            if accepted && name == "r1" && status == Alive {
                members.pod_deleted(pod);
                let expected = if socket == POD { Down } else { Alive };
                assert_eq!(state.read()["r1"].status(), expected, "{case}");
            }
        }
    }
}

#[test]
fn a_custom_member_name_cannot_bypass_a_change_at_the_dialled_socket() {
    use NodeStatus::{Alive, Suspected};

    for (socket, replace, current) in [
        (POD, true, false),
        (POD, false, true),
        (ELSEWHERE, true, true),
    ] {
        for success in [true, false] {
            let (state, members, _) = watched_pod("blue/r1");
            let target = entry("gateway", socket, Alive, None);
            gossip(&state, "m").merge_state(vec![target.clone()]);
            let pending = Probe::start(&target, &state.read(), "m");
            if replace {
                members.pod_replaced("blue/r1");
            }
            members.pod_ready("blue/r1", POD.into());
            let recorded = if success {
                let reply = answer("gateway", socket, Alive);
                GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
            } else {
                write_member(
                    &mut state.write(),
                    "m",
                    Write::Retire {
                        probe: &pending,
                        answered: None,
                    },
                )
                .is_some()
            };
            assert_eq!(
                recorded, current,
                "{socket}, replace={replace}, success={success}"
            );
            let expected = if current && !success {
                Suspected
            } else {
                Alive
            };
            assert_eq!(state.read()["gateway"].status(), expected);
        }
    }
}

#[tokio::test]
async fn a_failed_probe_can_only_mark_the_uid_it_dialled_down() {
    use NodeStatus::{Alive, Down, Suspected};

    for (replaced, expected) in [(true, Suspected), (false, Down)] {
        let (listener, address) = bind_node().await;
        let (peer, socket) = bind_node().await;
        let state = table(&[&entry("m", &address.to_string(), Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let (_, pod) = members.pod_ready("r1", socket.to_string()).expect("pod");
        confirm(&state, &pod, "r1", &pod.address);
        members.pod_not_ready("r1");
        members.pod_ready("r1", socket.to_string());
        let suspected = state.read()["r1"].clone();
        assert_eq!(suspected.status(), Suspected);

        let controller = GossipController::new(
            Arc::clone(&state),
            address,
            "m",
            Vec::new(),
            Dialer::new(None),
            Arc::default(),
        );
        let (stop, signal) = watch::channel(false);
        let round = controller.event_loop(signal);
        tokio::pin!(round);
        let (connection, _) = tokio::select! {
            accepted = peer.accept() => accepted.expect("probe connection"),
            result = &mut round => panic!("probe ended before connecting: {result:?}"),
        };
        let (remote, addr) = bind_node().await;
        let observer = entry("observer", &addr.to_string(), Alive, None);
        let observed = table(&[&observer]);
        let server = GossipService::new(Arc::clone(&observed), addr, addr, "observer")
            .prepare(Some(remote))
            .await
            .expect("observer");
        gossip(&state, "m").merge_state(vec![observer]);
        if replaced {
            members.pod_replaced("r1");
        }
        members.pod_ready("r1", socket.to_string());
        assert_eq!(state.read()["r1"], suspected);
        stop.send(true).expect("stop after this round");
        drop(peer);
        drop(connection);
        tokio::select! {
            result = &mut round => result.expect("the round ended"),
            result = server.serve(future::pending()) => panic!("observer stopped: {result:?}"),
            _ = listener.accept() => panic!("a local verdict went through the network"),
        }
        let current = state.read()["r1"].clone();
        assert_eq!(current.status(), expected, "replaced={replaced}");
        assert_eq!(observed.read().get("r1"), (!replaced).then_some(&current));
    }
}
