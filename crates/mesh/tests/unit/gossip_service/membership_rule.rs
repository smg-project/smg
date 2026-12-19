use std::{collections::BTreeMap, net::SocketAddr, sync::Arc};

use super::super::{ClusterState, GossipService, NodeState, NodeStatus, NodeUpdate};
use crate::{
    gossip_controller::GossipController,
    membership::{restart_targets, write_member, MemberTable, Probe, Write, DISCOVERED},
    MeshServerBuilder,
};

const POD: &str = "10.1.0.1:7100";
const ELSEWHERE: &str = "10.1.0.2:7100";
const OWN: &str = "10.9.0.9:7100";
const ANOTHER_POD: &str = "10.1.0.3:7100";
const MOVED: &str = "10.1.0.4:7100";

fn entry(name: &str, address: &str, status: NodeStatus, mark: Option<&str>) -> NodeState {
    let metadata = mark.map(|name| (DISCOVERED.to_string(), name.as_bytes().to_vec()));
    NodeState {
        name: name.to_string(),
        address: address.to_string(),
        status: status as i32,
        version: 5,
        metadata: metadata.into_iter().collect(),
    }
}

fn table(entries: &[&NodeState]) -> ClusterState {
    let entries = entries
        .iter()
        .map(|entry| (entry.name.clone(), (*entry).clone()));
    Arc::new(parking_lot::RwLock::new(
        entries.collect::<BTreeMap<_, _>>(),
    ))
}

/// `node`'s gossip service, which merges a peer's table into `state`.
fn gossip(state: &ClusterState, node: &str) -> GossipService {
    let address: SocketAddr = "127.0.0.1:39536".parse().unwrap();
    GossipService::new(Arc::clone(state), address, address, node)
}

fn answer(name: &str, address: &str, status: NodeStatus) -> NodeUpdate {
    NodeUpdate {
        name: name.to_string(),
        address: address.to_string(),
        status: status as i32,
    }
}

/// The peer's entry after `write` acts on a Ready pod at version 5.
fn peers_entry(write: impl Fn(&ClusterState, &NodeState)) -> NodeState {
    let pod = entry("r1", POD, NodeStatus::Alive, Some(""));
    let peer = table(&[&pod]);
    write(&peer, &pod);
    let written = peer.read()["r1"].clone();
    written
}

#[test]
fn a_restart_at_version_one_needs_a_fresh_answer_to_advance_past_a_departure() {
    use NodeStatus::{Alive, Down, Leaving};

    let own = entry("m", OWN, Alive, None);
    for (status, socket) in [(Down, POD), (Down, ELSEWHERE), (Leaving, ELSEWHERE)] {
        for relayed in [false, true] {
            let departed = NodeState {
                version: 3,
                ..entry("r1", POD, status, None)
            };
            let state = table(&[&own, &departed]);
            let seed = gossip(&state, "m");
            let restarted = NodeState {
                version: 1,
                ..entry("r1", socket, Alive, None)
            };
            assert!(!seed.merge_state(vec![restarted]));
            assert_eq!(state.read()["r1"], departed);
            let target = {
                let held = state.read();
                let (member, address) = restart_targets(&held, "m")
                    .next()
                    .expect("a low version supplies a socket to probe");
                assert_eq!(address, socket);
                NodeState {
                    address: address.to_owned(),
                    ..member.clone()
                }
            };
            assert!(Probe::can_relay(&state.read(), "m", &target));
            let probe = Probe::start(&target, &state.read(), "m");
            let reply = answer("r1", socket, Alive);
            if relayed {
                assert!(GossipController::record_relayed_answer(
                    &state, "m", &probe, OWN, &reply,
                ));
            } else {
                GossipController::record_in_table(&state, "m", &probe, &reply)
                    .expect("the restarted member answered");
            }
            let expected = NodeState {
                version: 4,
                ..entry("r1", socket, Alive, None)
            };
            assert_eq!(
                state.read()["r1"],
                expected,
                "{status:?}, relayed={relayed}"
            );
            assert_eq!(state.read()["m"], own);
            if status == Down {
                let peer = table(&[&departed]);
                gossip(&peer, "reader").merge_state(Probe::state_sync(&state.read(), "m").nodes);
                assert_eq!(peer.read()["r1"], expected);
            }
        }
    }
}

#[test]
fn a_confirmed_target_can_restore_another_name_only_while_its_socket_stays_current() {
    use NodeStatus::{Alive, Down, Leaving};

    let target = entry("old", POD, Alive, None);
    let moved = NodeState {
        version: 6,
        ..entry("old", ELSEWHERE, Alive, None)
    };
    let returned = NodeState {
        version: 7,
        ..target.clone()
    };
    for (during, accepted) in [
        (vec![moved.clone()], false),
        (vec![moved, returned], false),
        (vec![], true),
    ] {
        for status in [Leaving, Down] {
            let departed = entry("r1", ELSEWHERE, status, None);
            let state = table(&[&entry("m", OWN, Alive, None), &departed, &target]);
            let pending = Probe::start(&target, &state.read(), "m");
            gossip(&state, "m").merge_state(during.clone());
            let reply = answer("r1", POD, Alive);
            let recorded = GossipController::record_in_table(&state, "m", &pending, &reply);
            assert_eq!(recorded.is_some(), accepted, "{status:?}, {during:?}");
            if accepted {
                let held = state.read();
                assert_eq!((held["r1"].status(), held["r1"].version), (Alive, 6));
                assert_eq!(held["old"].status(), Down);
            } else {
                assert_eq!(state.read()["r1"], departed);
                assert_eq!(&state.read()["old"], during.last().expect("moved target"));
            }
        }
    }
}

#[test]
fn an_answer_cannot_move_a_member_that_changed_during_the_dial() {
    use NodeStatus::{Alive, Down, Leaving, Suspected};

    let pod = entry("pod", POD, Alive, Some(""));
    let seed = entry("init_peer", POD, Suspected, None);
    let member = entry("r1", ELSEWHERE, Alive, None);
    let moved = NodeState {
        version: 6,
        ..entry("r1", "10.1.0.3:7100", Alive, None)
    };
    let down = NodeState {
        version: 6,
        ..entry("r1", ELSEWHERE, Down, None)
    };
    let restarted = NodeState {
        version: 7,
        ..member.clone()
    };
    for (before, during) in [
        (None, vec![moved.clone()]),
        (Some(&member), vec![moved.clone()]),
        (Some(&member), vec![down.clone(), restarted.clone()]),
        (Some(&down), vec![restarted]),
    ] {
        for join in [false, true] {
            for relayed in [false, true] {
                for status in [Alive, Leaving] {
                    let state = table(&[&entry("m", OWN, Alive, None), &pod]);
                    if let Some(before) = before {
                        state.write().insert("r1".into(), before.clone());
                    }
                    let probe = if join {
                        Probe::join(&seed, &state.read(), "m")
                    } else {
                        Probe::start(&pod, &state.read(), "m")
                    };
                    gossip(&state, "m").merge_state(during.clone());
                    let latest = during.last().expect("gossip update");
                    assert_eq!(&state.read()["r1"], latest);
                    let reply = answer("r1", ELSEWHERE, status);
                    if relayed {
                        GossipController::record_relayed_answer(&state, "m", &probe, OWN, &reply);
                    } else {
                        assert!(
                            GossipController::record_in_table(&state, "m", &probe, &reply)
                                .is_none()
                        );
                    }
                    assert_eq!(&state.read()["r1"], latest, "{during:?}, {status:?}");
                    assert_eq!(
                        state.read()["pod"],
                        pod,
                        "a refused answer retires no alias"
                    );
                }
            }
        }
    }
}

#[test]
fn moving_away_and_back_invalidates_direct_and_alias_probes() {
    use NodeStatus::Alive;

    let pod = entry("pod", "10.1.0.3:7100", Alive, Some(""));
    let member = entry("r1", POD, Alive, None);
    for target in [&member, &pod] {
        let state = table(&[&entry("m", OWN, Alive, None), &pod, &member]);
        let pending = Probe::start(target, &state.read(), "m");
        for socket in [ELSEWHERE, POD] {
            let current = state.read()["r1"].clone();
            let probe = Probe::start(&current, &state.read(), "m");
            let reply = answer("r1", socket, Alive);
            GossipController::record_in_table(&state, "m", &probe, &reply)
                .expect("the member announced its move");
        }
        let late = answer("r1", ELSEWHERE, Alive);
        assert!(GossipController::record_in_table(&state, "m", &pending, &late).is_none());
        let held = state.read();
        assert_eq!(held["r1"].address, POD);
        assert_eq!(held["r1"].version, 7);
        assert_eq!(held["pod"], pod);
    }
}

#[test]
fn a_new_pod_socket_reaches_other_peers_only_after_its_member_answers() {
    use NodeStatus::Alive;

    let own = entry("m", OWN, Alive, None);
    let state = table(&[&own]);
    let members = MemberTable::new(Arc::clone(&state), "m");
    let (_, pod) = members.pod_ready("r1", POD.into()).expect("discovery");
    let probe = Probe::start(&pod, &state.read(), "m");
    let reply = answer("r1", ELSEWHERE, Alive);
    let confirmed = GossipController::record_in_table(&state, "m", &probe, &reply)
        .expect("confirmed at the advertised socket");
    let reader = table(&[&confirmed]);
    let moved = "10.1.0.3:7100";
    for (socket, pending) in [(POD, None), (POD, None), (moved, Some(moved))] {
        assert!(members.pod_ready("r1", socket.into()).is_none());
        let sent = Probe::state_sync(&state.read(), "m");
        gossip(&reader, "reader").merge_state(sent.nodes);
        assert_eq!(state.read()["r1"], confirmed);
        assert_eq!(reader.read()["r1"], confirmed);
        let held = state.read();
        let next = restart_targets(&held, "m").next().map(|(_, addr)| addr);
        assert_eq!(next, pending);
    }
    let target = NodeState {
        address: moved.into(),
        ..confirmed.clone()
    };
    let probe = Probe::start(&target, &state.read(), "m");
    let reply = answer("r1", moved, Alive);
    let updated = GossipController::record_in_table(&state, "m", &probe, &reply)
        .expect("the member confirmed its move");
    assert_eq!(updated.address, moved);
    assert_eq!(updated.version, confirmed.version + 1);
    assert!(!crate::is_discovered(&updated));
    let sent = Probe::state_sync(&state.read(), "m");
    gossip(&reader, "reader").merge_state(sent.nodes);
    assert_eq!(reader.read()["r1"], updated);
}

#[derive(Clone, Copy, Debug)]
enum ProbeWriter {
    Ready,
    Before,
    After,
    Relayed,
    Alias,
}

#[test]
fn only_a_probe_started_after_the_departure_can_restore_a_member() {
    use NodeStatus::{Alive, Down, Leaving};
    use ProbeWriter::{After, Alias, Before, Ready, Relayed};

    let word = |status| entry("r1", POD, status, None);
    let ready = |version| NodeState {
        version,
        ..entry("r1", POD, Alive, Some(""))
    };
    let live = |version| NodeState {
        version,
        ..entry("r1", ELSEWHERE, Alive, None)
    };
    let writers = [Ready, Before, After, Relayed, Alias];
    let cases = [
        (
            Some(Alive),
            [word(Alive), word(Alive), live(6), live(6), live(6)],
        ),
        (
            Some(Leaving),
            [word(Leaving), word(Leaving), live(6), live(6), live(6)],
        ),
        (
            Some(Down),
            [ready(6), word(Down), live(6), live(6), live(6)],
        ),
        (None, [ready(1), live(1), live(1), live(1), live(1)]),
    ];
    let reply = answer("r1", ELSEWHERE, Alive);
    let mut wrong = Vec::new();
    for (held, expected) in cases {
        for (writer, want) in writers.into_iter().zip(expected) {
            let state = table(&[&entry("m", OWN, Alive, None)]);
            let members = MemberTable::new(Arc::clone(&state), "m");
            let earlier = if held.is_some() {
                let earlier = NodeState {
                    version: 4,
                    ..word(Alive)
                };
                gossip(&state, "m").merge_state(vec![earlier.clone()]);
                earlier
            } else {
                entry("init_peer", POD, NodeStatus::Suspected, None)
            };
            let early = if held.is_some() {
                Probe::start(&earlier, &state.read(), "m")
            } else {
                Probe::join(&earlier, &state.read(), "m")
            };
            if let Some(status) = held {
                gossip(&state, "m").merge_state(vec![word(status)]);
            }
            match writer {
                Ready => {
                    members.pod_ready("r1", POD.to_string());
                }
                Before => {
                    GossipController::record_in_table(&state, "m", &early, &reply);
                }
                After | Relayed | Alias => {
                    // A Ready event supplies the socket for a probe after a leave.
                    let (name, socket) = if matches!(writer, Alias) {
                        ("pod", "10.1.0.3:7100")
                    } else {
                        ("r1", POD)
                    };
                    members.pod_ready(name, socket.to_string());
                    let target = state.read()[name].clone();
                    let probe = Probe::start(&target, &state.read(), "m");
                    if matches!(writer, Relayed) {
                        assert!(GossipController::record_relayed_answer(
                            &state, "m", &probe, OWN, &reply,
                        ));
                    } else {
                        GossipController::record_in_table(&state, "m", &probe, &reply);
                    }
                }
            }
            let got = state.read().get("r1").cloned();
            if got.as_ref() != Some(&want) {
                wrong.push(format!("{held:?} / {writer:?}: {got:?}, expected {want:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn an_alias_stays_probeable_while_its_member_answers_leaving() {
    use NodeStatus::{Alive, Down, Leaving};

    let pod = entry("r1", POD, Alive, Some(""));
    let state = table(&[&entry("m", OWN, Alive, None), &pod]);
    let probe = Probe::start(&pod, &state.read(), "m");
    let draining = answer("Mesh_ab", ELSEWHERE, Leaving);
    GossipController::record_in_table(&state, "m", &probe, &draining);
    assert_eq!(state.read()["Mesh_ab"].status, Leaving as i32);
    assert_eq!(state.read()["r1"], pod);

    let retry = Probe::start(&pod, &state.read(), "m");
    let restarted = answer("Mesh_ab", ELSEWHERE, Alive);
    GossipController::record_in_table(&state, "m", &retry, &restarted);
    assert_eq!(state.read()["Mesh_ab"].status, Alive as i32);
    assert_eq!(state.read()["r1"].status, Down as i32);
}

#[test]
fn an_alias_survives_a_leave_during_the_probe_until_a_fresh_answer() {
    use NodeStatus::{Alive, Down, Leaving};

    let pod = entry("r1", POD, Alive, Some(""));
    let leave = entry("Mesh_ab", ELSEWHERE, Leaving, None);
    let reply = answer("Mesh_ab", ELSEWHERE, Alive);
    for relayed in [false, true] {
        let state = table(&[&entry("m", OWN, Alive, None), &pod]);
        let record = |probe: &Probe<'_>| {
            if relayed {
                assert!(GossipController::record_relayed_answer(
                    &state, "m", probe, OWN, &reply,
                ));
            } else {
                GossipController::record_in_table(&state, "m", probe, &reply);
            }
        };
        let pending = Probe::start(&pod, &state.read(), "m");
        gossip(&state, "m").merge_state(vec![leave.clone()]);
        record(&pending);
        assert_eq!(state.read()["Mesh_ab"], leave);
        assert_eq!(state.read()["r1"], pod);

        let fresh = Probe::start(&pod, &state.read(), "m");
        record(&fresh);
        let member = NodeState {
            version: 6,
            ..entry("Mesh_ab", ELSEWHERE, Alive, None)
        };
        let alias = NodeState {
            version: 6,
            ..entry("r1", POD, Down, Some("Mesh_ab"))
        };
        assert_eq!(state.read()["Mesh_ab"], member);
        assert_eq!(state.read()["r1"], alias);

        let next = NodeState {
            version: 7,
            ..leave.clone()
        };
        gossip(&state, "m").merge_state(vec![next.clone()]);
        record(&fresh);
        assert_eq!(state.read()["Mesh_ab"], next);
    }
}

/// Each `w` marks a changed entry in the order of `held`.
#[test]
fn each_writer_moves_only_the_held_entries_its_row_names() {
    use NodeStatus::{Alive, Down, Leaving, Suspected};

    let held = [
        Some(entry("r1", POD, Alive, None)),
        Some(entry("r1", POD, Suspected, None)),
        Some(entry("r1", POD, Leaving, None)),
        Some(entry("r1", POD, Down, None)),
        Some(entry("r1", POD, Alive, Some(""))),
        Some(entry("r1", POD, Suspected, Some(""))),
        Some(entry("r1", POD, Down, Some(""))),
        Some(entry("r1", POD, Down, Some("Mesh_ab"))),
        None,
    ];
    let merged = |incoming: NodeState| {
        move |state: &ClusterState, _: Option<&NodeState>| {
            gossip(state, "m").merge_state(vec![incoming.clone()]);
        }
    };
    let versioned = |status, version, mark| NodeState {
        version,
        ..entry("r1", POD, status, mark)
    };
    let verdict = |status, mark| {
        let probed = entry("r1", POD, status, mark);
        GossipController::probe_verdict(&probed, &probed).expect("a verdict")
    };
    let members = |state: &ClusterState| MemberTable::new(Arc::clone(state), "m");
    let seen_ready_at = |address: &'static str| {
        move |state: &ClusterState, held: Option<&NodeState>| {
            members(state).pod_ready("r1", address.to_string());
            let mut table = state.write();
            match held {
                Some(held) => table.insert("r1".to_string(), held.clone()),
                None => table.remove("r1"),
            };
        }
    };
    let ended = |seen: Option<&'static str>, end: fn(&MemberTable)| {
        move |state: &ClusterState, held: Option<&NodeState>| {
            if let Some(address) = seen {
                seen_ready_at(address)(state, held);
            }
            end(&members(state));
        }
    };
    let deleted: fn(&MemberTable) = |members| drop(members.pod_deleted("r1"));
    let replaced: fn(&MemberTable) = |members| members.pod_replaced("r1");
    let peers_ready = |address: &'static str| {
        peers_entry(|peer, _| {
            MemberTable::new(Arc::clone(peer), "p").pod_ready("r1", address.to_string());
        })
    };
    let peers_retirement = peers_entry(|peer, pod| {
        let answered = answer("Mesh_ab", POD, Alive);
        let probe = Probe::start(pod, &peer.read(), "p");
        GossipController::record_in_table(peer, "p", &probe, &answered);
    });
    let reply = |name: &'static str, status| {
        move |state: &ClusterState, held: Option<&NodeState>| {
            let seed = entry("init_peer", POD, Suspected, None);
            if held.is_some_and(|node| node.status() == Leaving) {
                assert!(members(state).pod_ready("r1", POD.to_owned()).is_none());
            }
            let probe = match held {
                Some(member) if member.status() != Down => Probe::start(member, &state.read(), "m"),
                _ => Probe::join(&seed, &state.read(), "m"),
            };
            GossipController::record_in_table(state, "m", &probe, &answer(name, POD, status));
        }
    };
    type Writer<'a> = Box<dyn Fn(&ClusterState, Option<&NodeState>) + 'a>;
    let rows: Vec<(&str, Writer<'_>, &str)> = vec![
        (
            "a peer's word, later",
            Box::new(merged(versioned(Alive, 6, None))),
            "ww-wwwwww",
        ),
        (
            "a peer's word, same version",
            Box::new(merged(versioned(Alive, 5, None))),
            "----wwwww",
        ),
        (
            "a peer's leave, same version",
            Box::new(merged(versioned(Leaving, 5, None))),
            "-w--wwwww",
        ),
        (
            "a peer's word, earlier",
            Box::new(merged(versioned(Alive, 4, None))),
            "--------w",
        ),
        (
            "a peer's verdict on a ready pod",
            Box::new(merged(verdict(Alive, Some("")))),
            "ww-wwwwww",
        ),
        (
            "a peer's Down verdict on a word",
            Box::new(merged(verdict(Suspected, None))),
            "ww-wwwwww",
        ),
        (
            "a peer's ready pod",
            Box::new(merged(peers_ready(POD))),
            "---wwwwww",
        ),
        (
            "a peer's ready pod elsewhere",
            Box::new(merged(peers_ready(ELSEWHERE))),
            "---wwwwww",
        ),
        (
            "a peer's retirement",
            Box::new(merged(peers_retirement)),
            "ww-wwwwww",
        ),
        (
            "a ready pod",
            Box::new(|state: &ClusterState, _: Option<&NodeState>| {
                members(state).pod_ready("r1", POD.to_string());
            }),
            "---wwwwww",
        ),
        (
            "a ready pod elsewhere",
            Box::new(|state: &ClusterState, _: Option<&NodeState>| {
                members(state).pod_ready("r1", ELSEWHERE.to_string());
            }),
            "---wwwwww",
        ),
        ("a deleted pod", Box::new(ended(None, deleted)), "ww--ww-w-"),
        (
            "a deleted pod seen ready here",
            Box::new(ended(Some(POD), deleted)),
            "ww--ww-w-",
        ),
        (
            "a deleted pod seen ready elsewhere",
            Box::new(ended(Some(ELSEWHERE), deleted)),
            "ww-----w-",
        ),
        (
            "a replacement pod",
            Box::new(ended(None, replaced)),
            "----ww-w-",
        ),
        (
            "a replacement pod seen ready elsewhere",
            Box::new(ended(Some(ELSEWHERE), replaced)),
            "-------w-",
        ),
        (
            "a pod not ready",
            Box::new(|state: &ClusterState, _: Option<&NodeState>| {
                members(state).pod_not_ready_at("r1", None);
            }),
            "w---w----",
        ),
        (
            "a probe's answer",
            Box::new(reply("r1", Alive)),
            "-wwwwwwww",
        ),
        (
            "a probe's leave",
            Box::new(reply("r1", Leaving)),
            "ww-wwwwww",
        ),
        (
            "a retirement",
            Box::new(reply("Mesh_ab", Alive)),
            "ww--ww---",
        ),
    ];
    let own = entry("m", OWN, Alive, None);
    let mut wrong = Vec::new();
    for (writer, write, expected) in rows {
        let moved: String = held
            .iter()
            .map(|held| {
                let state = table(&[&own]);
                if let Some(held) = held {
                    state.write().insert("r1".to_string(), held.clone());
                }
                write(&state, held.as_ref());
                if state.read().get("r1") == held.as_ref() {
                    '-'
                } else {
                    'w'
                }
            })
            .collect();
        if moved != expected {
            wrong.push(format!("{writer}: {moved}, not {expected}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A ready pod at a retired alias's address is probed again unless the
/// alias's member is live.
#[test]
fn a_ready_pod_replaces_an_alias_only_when_its_member_is_gone() {
    use NodeStatus::{Alive, Down, Leaving, Suspected};

    let alias = entry("r1", POD, Down, Some("Mesh_ab"));
    let mut wrong = Vec::new();
    for (member, replaced) in [
        (Some(Alive), false),
        (Some(Suspected), false),
        (Some(Down), true),
        (Some(Leaving), true),
        (None, true),
    ] {
        let state = table(&[&entry("m", OWN, Alive, None), &alias]);
        if let Some(status) = member {
            let member = entry("Mesh_ab", ELSEWHERE, status, None);
            state.write().insert(member.name.clone(), member);
        }
        MemberTable::new(Arc::clone(&state), "m").pod_ready("r1", POD.to_string());
        if (state.read()["r1"] != alias) != replaced {
            wrong.push(format!("{member:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

fn watched_pod() -> (ClusterState, MemberTable, NodeState) {
    let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
    let members = MemberTable::new(Arc::clone(&state), "m");
    let (_, pod) = members.pod_ready("r1", POD.into()).expect("ready pod");
    (state, members, pod)
}

fn confirm(state: &ClusterState, target: &NodeState, name: &str, address: &str) {
    let probe = Probe::start(target, &state.read(), "m");
    let reply = answer(name, address, NodeStatus::Alive);
    GossipController::record_in_table(state, "m", &probe, &reply).expect("fresh reply");
}

/// The old pod's alias and its pending probes end with its UID, so a new
/// pod at the same socket is probed while the old pod's member lives.
#[test]
fn only_a_fresh_reply_can_retire_a_replacement_at_the_same_socket() {
    type End = fn(&MemberTable);
    let replaced: End = |members| members.pod_replaced("r1");
    let deleted: End = |members| {
        members.pod_deleted("r1");
    };
    for (end, ending) in [(replaced, "replaced"), (deleted, "deleted")] {
        for reply_first in [true, false] {
            let case = format!("{ending}, reply first: {reply_first}");
            let (state, members, pod) = watched_pod();
            let pending = Probe::start(&pod, &state.read(), "m");
            if !reply_first {
                end(&members);
            }
            let old = answer("old", ELSEWHERE, NodeStatus::Alive);
            let late = GossipController::record_in_table(&state, "m", &pending, &old);
            if reply_first {
                end(&members);
            }
            members.pod_ready("r1", POD.into());

            let replacement = state.read()["r1"].clone();
            assert_eq!(replacement.status(), NodeStatus::Alive, "{case}");
            assert_eq!(late.is_some(), reply_first, "{case}");
            assert!(replacement.metadata[DISCOVERED].is_empty(), "{case}");
            confirm(&state, &replacement, "new", POD);
            assert_eq!(state.read()["r1"].metadata[DISCOVERED], b"new", "{case}");
        }
    }
}

/// A pod's end voids a join's reply sent before it, with no new version.
#[test]
fn a_pods_end_voids_a_join_reply_while_its_discovery_is_down() {
    type End = fn(&MemberTable);
    let deleted: End = |members| drop(members.pod_deleted("r1"));
    let replaced: End = |members| members.pod_replaced("r1");
    for (end, ending) in [(deleted, "deleted"), (replaced, "replaced")] {
        let (state, members, _) = watched_pod();
        members.pod_deleted("r1");
        let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
        let pending = Probe::join(&seed, &state.read(), "m");
        end(&members);
        let old = answer("r1", POD, NodeStatus::Alive);
        let late = GossipController::record_in_table(&state, "m", &pending, &old);
        assert!(late.is_none(), "{ending}");
        assert_eq!(state.read()["r1"].status(), NodeStatus::Down, "{ending}");
    }
}

#[test]
fn a_pods_end_leaves_the_replies_of_probes_at_other_sockets() {
    type End = fn(&MemberTable);
    let deleted: End = |members| drop(members.pod_deleted("r2"));
    let replaced: End = |members| members.pod_replaced("r2");
    for (end, ending) in [(deleted, "deleted"), (replaced, "replaced")] {
        for join in [false, true] {
            let (state, members, pod) = watched_pod();
            members.pod_ready("r2", ELSEWHERE.into());
            let pending = if join {
                Probe::join(&pod, &state.read(), "m")
            } else {
                Probe::start(&pod, &state.read(), "m")
            };
            end(&members);
            let reply = answer("r1", POD, NodeStatus::Alive);
            let late = GossipController::record_in_table(&state, "m", &pending, &reply);
            assert!(late.is_some(), "r2 {ending}, join: {join}");
        }
    }
}

/// A reply meets each pod end since its dial across the ring's wrap, and no more than it keeps.
#[test]
fn a_reply_is_checked_against_the_ring_of_pod_ends_to_its_bounds() {
    let mut wrong = Vec::new();
    // Unrelated ends before and after the dial, an end at the probed socket, the verdict.
    for (before, after, ends_there, counts) in [
        (32, 64, false, true),
        (0, 65, false, false),
        (63, 1, true, false),
    ] {
        let (state, members, pod) = watched_pod();
        let unrelated_end = || drop(members.pod_deleted("r2"));
        (0..before).for_each(|_| unrelated_end());
        let pending = Probe::start(&pod, &state.read(), "m");
        (0..after).for_each(|_| unrelated_end());
        if ends_there {
            members.pod_not_ready_at("r3", Some(POD.into()));
            members.pod_deleted("r3");
        }
        let reply = answer("r1", POD, NodeStatus::Alive);
        let late = GossipController::record_in_table(&state, "m", &pending, &reply);
        if late.is_some() != counts {
            wrong.push((before, after, ends_there));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A pod's end voids the probes sent before it to the address its member gave too.
#[test]
fn a_pods_end_voids_the_replies_of_probes_at_its_members_address() {
    use NodeStatus::{Down, Suspected};

    let mut wrong = Vec::new();
    // A join sent while the pod terminates and answered after it is gone, or a
    // probe of the member answered after a new pod, not yet ready, replaced it.
    for (case, gave, join, expected) in [
        ("join over termination", POD, true, Down),
        ("probe over a replacement", ELSEWHERE, false, Suspected),
    ] {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "r1", gave);
        let member = state.read()["r1"].clone();
        let seed = entry("init_peer", POD, Suspected, None);
        let pending = if join {
            members.pod_terminating("r1", Some(POD.into()));
            let pending = Probe::join(&seed, &state.read(), "m");
            members.pod_deleted("r1");
            pending
        } else {
            let pending = Probe::start(&member, &state.read(), "m");
            members.pod_replaced("r1");
            members.pod_not_ready_at("r1", None);
            pending
        };
        let old = answer("r1", gave, NodeStatus::Alive);
        let late = GossipController::record_in_table(&state, "m", &pending, &old);
        if late.is_some() || state.read()["r1"].status() != expected {
            wrong.push(case);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A pod's end voids replies dialled where its watch saw it, Ready or not, or given under
/// a name it answered as there, and clears every alias under its name.
#[test]
fn a_pods_end_is_at_the_sockets_its_watch_saw_until_it_is_gone() {
    type Row = fn() -> bool;
    let elsewhere_stands: Row = || {
        let (state, members, _) = watched_pod();
        let newer = NodeState {
            version: 9,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        members.pod_terminating("r1", Some(POD.into()));
        members.pod_deleted("r1");
        let held = state.read()["r1"].clone();
        held == newer
    };
    let elsewhere_stands_a_replacement_not_ready: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let discovery = entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""));
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        members.pod_replaced("r1");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let held = state.read()["r1"].clone();
        held == discovery
    };
    let never_ready_join_void: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_deleted("r1");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
        let pending = Probe::join(&seed, &state.read(), "m");
        members.pod_deleted("r1");
        let old = answer("r1", POD, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &old).is_none()
    };
    let reused_address_counts: Row = || {
        let state = table(&[
            &entry("m", OWN, NodeStatus::Alive, None),
            &entry("r1", ELSEWHERE, NodeStatus::Alive, None),
            &entry("r2", ELSEWHERE, NodeStatus::Leaving, None),
        ]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_ready("r2", ANOTHER_POD.into());
        let r1 = state.read()["r1"].clone();
        let pending = Probe::start(&r1, &state.read(), "m");
        members.pod_deleted("r2");
        let reply = answer("r1", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let never_ready_alias_ends: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let discovery = entry("r1", POD, NodeStatus::Alive, Some(""));
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "old", ELSEWHERE);
        members.pod_replaced("r1");
        let held = state.read()["r1"].clone();
        held.metadata[DISCOVERED].is_empty()
    };
    let first_seen_not_ready: Row = || {
        let state = table(&[
            &entry("m", OWN, NodeStatus::Alive, None),
            &entry("r1", POD, NodeStatus::Alive, None),
        ]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let held = state.read()["r1"].clone();
        let pending = Probe::start(&held, &state.read(), "m");
        members.pod_replaced("r1");
        members.pod_ready("r1", POD.into());
        let late = answer("r1", POD, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let left_socket_alias_ends: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "old", ELSEWHERE);
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        members.pod_replaced("r1");
        let held = state.read()["r1"].clone();
        held.metadata[DISCOVERED].is_empty()
    };
    let joined_member_address_void: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
        let join = Probe::join(&seed, &state.read(), "m");
        let joined = answer("r1", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &join, &joined).expect("joined");
        let member = state.read()["r1"].clone();
        let pending = Probe::start(&member, &state.read(), "m");
        members.pod_replaced("r1");
        members.pod_not_ready_at("r1", None);
        let old = answer("r1", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &old).is_none()
    };
    let withdrawn_member_join_void: Row = || {
        let (state, members, _) = watched_pod();
        let member = NodeState {
            version: 9,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, None)
        };
        gossip(&state, "m").merge_state(vec![member]);
        members.pod_terminating("r1", Some(POD.into()));
        let seed = entry("init_peer", ELSEWHERE, NodeStatus::Suspected, None);
        let pending = Probe::join(&seed, &state.read(), "m");
        members.pod_deleted("r1");
        let old = answer("r1", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &old).is_none()
    };
    let socketless_termination_stands: Row = || {
        let (state, members, _) = watched_pod();
        let newer = NodeState {
            version: 9,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        members.pod_replaced("r1");
        members.pod_terminating("r1", None);
        let held = state.read()["r1"].clone();
        held == newer
    };
    let newer_discovery_at_withdrawn_member_stands: Row = || {
        let (state, members, _) = watched_pod();
        let member = NodeState {
            version: 9,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, None)
        };
        gossip(&state, "m").merge_state(vec![member]);
        members.pod_terminating("r1", Some(POD.into()));
        let newer = NodeState {
            version: 11,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        members.pod_deleted("r1");
        let held = state.read()["r1"].clone();
        held == newer
    };
    let socket_left_for_own_void: Row = || {
        let (state, members, pod) = watched_pod();
        let pending = Probe::start(&pod, &state.read(), "m");
        members.pod_ready("r1", OWN.into());
        members.pod_terminating("r1", None);
        members.pod_deleted("r1");
        let old = answer("r1", POD, NodeStatus::Alive);
        let late = GossipController::record_in_table(&state, "m", &pending, &old);
        let held = state.read()["r1"].clone();
        late.is_none() && held.status() == NodeStatus::Down
    };
    let moved_members_left_address_counts: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "r1", ELSEWHERE);
        let member = state.read()["r1"].clone();
        confirm(&state, &member, "r1", MOVED);
        let r2 = entry("r2", ELSEWHERE, NodeStatus::Alive, None);
        gossip(&state, "m").merge_state(vec![r2.clone()]);
        let pending = Probe::start(&r2, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("r2", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let another_name_at_members_address_counts: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "r1", ELSEWHERE);
        let member = state.read()["r1"].clone();
        confirm(&state, &member, "r2", MOVED);
        let r2 = state.read()["r2"].clone();
        let pending = Probe::start(&r2, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("r2", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let restart_of_name_answered_at_socket_void: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "Mesh_a", ELSEWHERE);
        let member = NodeState {
            version: 9,
            ..entry("r1", MOVED, NodeStatus::Alive, None)
        };
        let leave = NodeState {
            version: 6,
            ..entry("Mesh_a", ELSEWHERE, NodeStatus::Leaving, None)
        };
        gossip(&state, "m").merge_state(vec![member, leave]);
        let restart = entry("Mesh_a", ELSEWHERE, NodeStatus::Alive, None);
        gossip(&state, "m").merge_state(vec![restart]);
        let held = state.read();
        let target = restart_targets(&held, "m")
            .find(|(held, _)| held.name == "Mesh_a")
            .map(|(held, _)| held.clone());
        drop(held);
        let Some(target) = target else {
            return false;
        };
        let pending = Probe::start(&target, &state.read(), "m");
        members.pod_terminating("r1", Some(POD.into()));
        members.pod_deleted("r1");
        let late = answer("Mesh_a", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_elsewhere_ends: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "old", ELSEWHERE);
        let newer = NodeState {
            version: 9,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        confirm(&state, &newer, "old", MOVED);
        members.pod_replaced("r1");
        members.pod_ready("r1", ELSEWHERE.into());
        let held = state.read()["r1"].clone();
        held.status() == NodeStatus::Alive
    };
    let probe_of_its_name_answered_as_another_void: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "a", ELSEWHERE);
        let newer = NodeState {
            version: 9,
            ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        let pending = Probe::start(&newer, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("b", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let successors_name_at_terminating_socket_counts: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_terminating("r1", Some(POD.into()));
        let Some((_, successor)) = members.pod_ready("r2", POD.into()) else {
            return false;
        };
        confirm(&state, &successor, "r2", ELSEWHERE);
        let r2 = state.read()["r2"].clone();
        let pending = Probe::start(&r2, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("r2", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let name_its_successor_answers_as_counts: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_terminating("r1", Some(POD.into()));
        let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
        let joined = answer("r2", ELSEWHERE, NodeStatus::Alive);
        let join = Probe::join(&seed, &state.read(), "m");
        GossipController::record_in_table(&state, "m", &join, &joined).expect("joined");
        members.pod_ready("r2", POD.into());
        let join = Probe::join(&seed, &state.read(), "m");
        GossipController::record_in_table(&state, "m", &join, &joined).expect("rejoined");
        let r2 = state.read()["r2"].clone();
        let pending = Probe::start(&r2, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("r2", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let name_answered_before_a_successor_stays: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "a", ELSEWHERE);
        members.pod_terminating("r1", Some(POD.into()));
        let newer = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        let reprobe = Probe::start(&newer, &state.read(), "m");
        members.pod_not_ready_at("r2", Some(POD.into()));
        let again = answer("a", ELSEWHERE, NodeStatus::Alive);
        if GossipController::record_in_table(&state, "m", &reprobe, &again).is_none() {
            return false;
        }
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let vacated_socket_counts: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_ready("r1", MOVED.into());
        members.pod_terminating("r1", Some(MOVED.into()));
        members.pod_ready("r2", POD.into());
        let r2 = state.read()["r2"].clone();
        confirm(&state, &r2, "r2", POD);
        let r2 = state.read()["r2"].clone();
        let pending = Probe::start(&r2, &state.read(), "m");
        members.pod_terminating("r1", Some(ANOTHER_POD.into()));
        let reply = answer("r2", POD, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_before_the_watch_ends_at_removal: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "a", ELSEWHERE);
        members.pod_ready("r1", POD.into());
        members.pod_terminating("r1", Some(POD.into()));
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_yielded_to_a_successor_counts: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "a", ELSEWHERE);
        members.pod_terminating("r1", Some(POD.into()));
        let newer = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        members.pod_not_ready_at("r2", Some(POD.into()));
        let reprobe = Probe::start(&newer, &state.read(), "m");
        let again = answer("a", ELSEWHERE, NodeStatus::Alive);
        if GossipController::record_in_table(&state, "m", &reprobe, &again).is_none() {
            return false;
        }
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_past_a_port_change_ends_at_removal: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "a", ELSEWHERE);
        members.pod_ready("r1", POD.into());
        members.pod_ready("r1", MOVED.into());
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_newer_than_a_terminating_claim_ends: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let Some((_, r0)) = members.pod_ready("r0", MOVED.into()) else {
            return false;
        };
        confirm(&state, &r0, "a", ELSEWHERE);
        members.pod_terminating("r0", Some(MOVED.into()));
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        let probe = Probe::start(&discovery, &state.read(), "m");
        let moved = answer("a", ANOTHER_POD, NodeStatus::Alive);
        if GossipController::record_in_table(&state, "m", &probe, &moved).is_none() {
            return false;
        }
        members.pod_ready("r1", POD.into());
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ANOTHER_POD, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_yielded_to_a_successor_that_terminates_counts: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "a", ELSEWHERE);
        members.pod_terminating("r1", Some(POD.into()));
        let newer = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        members.pod_not_ready_at("r2", Some(POD.into()));
        let reprobe = Probe::start(&newer, &state.read(), "m");
        let again = answer("a", ELSEWHERE, NodeStatus::Alive);
        if GossipController::record_in_table(&state, "m", &reprobe, &again).is_none() {
            return false;
        }
        members.pod_terminating("r2", Some(POD.into()));
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_another_pod_confirmed_since_counts: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "a", ELSEWHERE);
        let Some((_, r0)) = members.pod_ready("r0", MOVED.into()) else {
            return false;
        };
        confirm(&state, &r0, "a", ANOTHER_POD);
        members.pod_not_ready_at("r1", Some(POD.into()));
        members.pod_terminating("r0", Some(MOVED.into()));
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("a", ANOTHER_POD, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_at_a_socket_it_left_ends_with_the_namesake_there: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let left = state.read()["r1"].clone();
        confirm(&state, &left, "g", ELSEWHERE);
        let target = restart_probe_of(&state, "g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.namesake_ended("r1", vec![POD.into()]);
        let late = answer("g", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_a_restart_answers_again_ends: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "a", ELSEWHERE);
        let Some((_, r2)) = members.pod_ready("r2", MOVED.into()) else {
            return false;
        };
        confirm(&state, &r2, "a", ANOTHER_POD);
        members.pod_deleted("r2");
        let leave = NodeState {
            version: 50,
            ..entry("a", ANOTHER_POD, NodeStatus::Leaving, None)
        };
        gossip(&state, "m").merge_state(vec![leave]);
        gossip(&state, "m").merge_state(vec![entry("r1", POD, NodeStatus::Alive, Some(""))]);
        let Some(target) = restart_targets(&state.read(), "m")
            .find(|(held, _)| held.name == "r1")
            .map(|(held, address)| NodeState {
                address: address.to_string(),
                ..held.clone()
            })
        else {
            return false;
        };
        let retry = Probe::start(&target, &state.read(), "m");
        let back = answer("a", ANOTHER_POD, NodeStatus::Alive);
        let Some(back) = GossipController::record_in_table(&state, "m", &retry, &back) else {
            return false;
        };
        if back.status() != NodeStatus::Alive || back.version != 51 {
            return false;
        }
        members.pod_ready("r1", POD.into());
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ANOTHER_POD, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_a_socketless_pod_was_credited_ends_with_the_namesake_there: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", None);
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "g", ELSEWHERE);
        members.pod_replaced("r1");
        members.pod_ready("r1", ANOTHER_POD.into());
        let target = restart_probe_of(&state, "g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.namesake_ended("r1", vec![POD.into()]);
        let late = answer("g", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_of_a_promoted_namesake_ends_with_it: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let left = state.read()["r1"].clone();
        confirm(&state, &left, "g", ELSEWHERE);
        members.pod_deleted("r1");
        members.pod_ready("r1", POD.into());
        members.pod_took_name("r1", POD.into());
        let g = state.read()["g"].clone();
        let sent_before = Probe::start(&g, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("g", ELSEWHERE, NodeStatus::Leaving);
        if GossipController::record_in_table(&state, "m", &sent_before, &late).is_some() {
            return false;
        }
        let g = state.read()["g"].clone();
        let pending = Probe::start(&g, &state.read(), "m");
        members.namesake_ended("r2", vec![POD.into()]);
        let reply = answer("g", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_a_socketless_pod_was_credited_counts_past_a_new_answer: Row = || {
        let Some((state, members)) = old_then_new_at_pod(None) else {
            return false;
        };
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_credited_away_from_the_sight_counts_past_a_new_answer: Row = || {
        let Some((state, members)) = old_then_new_at_pod(Some(ANOTHER_POD)) else {
            return false;
        };
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_past_a_new_answer_counts_past_another_namesakes_end_there: Row = || {
        let Some((state, members)) = old_then_new_at_pod(None) else {
            return false;
        };
        members.pod_deleted("r1");
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.namesake_ended("r2", vec![POD.into()]);
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_past_a_new_answer_counts_past_a_namesakes_end_there: Row = || {
        let Some((state, members)) = old_then_new_at_pod(None) else {
            return false;
        };
        members.pod_deleted("r1");
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.namesake_ended("r1", vec![POD.into()]);
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_past_a_new_answer_counts_past_a_namesake_taking_the_name_there: Row = || {
        let Some((state, members)) = old_then_new_at_pod(None) else {
            return false;
        };
        members.pod_deleted("r1");
        members.pod_ready("r1", POD.into());
        members.pod_took_name("r1", POD.into());
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_a_namesake_confirmed_ends_with_it_past_a_vacated_discoverys_answer: Row = || {
        [false, true].into_iter().all(|r2_first| {
            let (state, members, _) = watched_pod();
            members.pod_ready("r2", POD.into());
            members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
            members.pod_not_ready_at("r2", Some("10.1.0.5:7100".into()));
            let r1 = state.read()["r1"].clone();
            let r2 = state.read()["r2"].clone();
            if r2_first {
                confirm(&state, &r2, "g", ELSEWHERE);
                confirm(&state, &r1, "g", ELSEWHERE);
            } else {
                confirm(&state, &r1, "g", ELSEWHERE);
                confirm(&state, &r2, "g", ELSEWHERE);
            }
            let target = restart_probe_of(&state, "g");
            let pending = Probe::start(&target, &state.read(), "m");
            members.namesake_ended("r1", vec![POD.into()]);
            let late = answer("g", MOVED, NodeStatus::Alive);
            GossipController::record_in_table(&state, "m", &pending, &late).is_none()
        })
    };
    let alias_answered_after_probed_pod_returns_mid_dial_ends_with_it: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_ready("r2", POD.into());
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        members.pod_not_ready_at("r2", Some("10.1.0.5:7100".into()));
        let first = state.read()["r1"].clone();
        confirm(&state, &first, "g", ELSEWHERE);
        let second = state.read()["r2"].clone();
        let probe = Probe::start(&second, &state.read(), "m");
        members.pod_not_ready_at("r2", Some(POD.into()));
        let reply = answer("g", ELSEWHERE, NodeStatus::Alive);
        if GossipController::record_in_table(&state, "m", &probe, &reply).is_none() {
            return false;
        }
        let target = restart_probe_of(&state, "g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.pod_deleted("r2");
        let late = answer("g", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_at_a_socket_it_comes_back_to_ends_with_it: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let left = state.read()["r1"].clone();
        confirm(&state, &left, "g", ELSEWHERE);
        members.pod_ready("r1", POD.into());
        let target = restart_probe_of(&state, "g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("g", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_a_namesake_confirmed_ends_with_it_past_another_pod_there: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let left = state.read()["r1"].clone();
        confirm(&state, &left, "g", ELSEWHERE);
        members.pod_not_ready_at("r2", Some(POD.into()));
        let target = restart_probe_of(&state, "g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.namesake_ended("r1", vec![POD.into()]);
        let late = answer("g", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_a_namesake_confirmed_ends_past_another_pods_answer_there: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let left = state.read()["r1"].clone();
        confirm(&state, &left, "g", ELSEWHERE);
        let Some((_, r2)) = members.pod_ready("r2", POD.into()) else {
            return false;
        };
        confirm(&state, &r2, "b", ANOTHER_POD);
        let target = restart_probe_of(&state, "g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.namesake_ended("r1", vec![POD.into()]);
        let late = answer("g", MOVED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_a_replacement_returns_to_counts: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", None);
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "old", ELSEWHERE);
        members.pod_deleted("r1");
        members.pod_ready("r1", POD.into());
        members.pod_not_ready_at("r1", Some(ANOTHER_POD.into()));
        let Some((_, pod)) = members.pod_ready("r1", POD.into()) else {
            return false;
        };
        confirm(&state, &pod, "new", MOVED);
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_a_socketless_pod_was_credited_counts_past_an_answer_before_the_watch: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", None);
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "old", ELSEWHERE);
        members.pod_deleted("r1");
        let newer = NodeState {
            version: 11,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        confirm(&state, &newer, "new", MOVED);
        members.pod_ready("r1", POD.into());
        let old = state.read()["old"].clone();
        let pending = Probe::start(&old, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("old", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_past_another_pods_answer_at_its_socket_ends: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "a", ELSEWHERE);
        let Some((_, r2)) = members.pod_ready("r2", POD.into()) else {
            return false;
        };
        confirm(&state, &r2, "b", MOVED);
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_past_an_answer_at_its_socket_as_it_terminates_ends: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "a", ELSEWHERE);
        members.pod_terminating("r1", Some(POD.into()));
        let newer = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        confirm(&state, &newer, "b", MOVED);
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_another_pod_confirmed_before_the_watch_counts: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "a", ELSEWHERE);
        let Some((_, r0)) = members.pod_ready("r0", MOVED.into()) else {
            return false;
        };
        confirm(&state, &r0, "a", ANOTHER_POD);
        members.pod_terminating("r0", Some(MOVED.into()));
        members.pod_not_ready_at("r1", Some(POD.into()));
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("a", ANOTHER_POD, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let alias_confirmed_after_another_pods_claim_ends: Row = || {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        let Some((_, r0)) = members.pod_ready("r0", MOVED.into()) else {
            return false;
        };
        confirm(&state, &r0, "a", ANOTHER_POD);
        confirm(&state, &discovery, "a", ELSEWHERE);
        members.pod_not_ready_at("r1", Some(POD.into()));
        members.pod_deleted("r0");
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_bound_where_it_arrives_later_ends: Row = || {
        let reached = "10.1.0.1:7200";
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let discovery = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "a", ELSEWHERE);
        let Some((_, r0)) = members.pod_ready("r0", MOVED.into()) else {
            return false;
        };
        confirm(&state, &r0, "a", ANOTHER_POD);
        members.pod_not_ready_at("r1", Some(POD.into()));
        members.pod_terminating("r0", Some(MOVED.into()));
        members.pod_deleted("r0");
        let newer = NodeState {
            version: 11,
            ..entry("r1", reached, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        confirm(&state, &newer, "a", ELSEWHERE);
        members.pod_not_ready_at("r1", Some(reached.into()));
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_bound_mid_dial_before_a_move_ends: Row = || {
        let retired = NodeState {
            version: 6,
            ..entry("r1", POD, NodeStatus::Down, Some(""))
        };
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None), &retired]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let report = entry("r1", POD, NodeStatus::Alive, Some(""));
        gossip(&state, "m").merge_state(vec![report]);
        let target = restart_targets(&state.read(), "m")
            .find(|(held, _)| held.name == "r1")
            .map(|(held, address)| NodeState {
                address: address.to_string(),
                ..held.clone()
            });
        let Some(target) = target else {
            return false;
        };
        let probe = Probe::start(&target, &state.read(), "m");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let reply = answer("Mesh_a", ELSEWHERE, NodeStatus::Alive);
        if GossipController::record_in_table(&state, "m", &probe, &reply).is_none() {
            return false;
        }
        members.pod_ready("r1", MOVED.into());
        let mesh_a = state.read()["Mesh_a"].clone();
        let pending = Probe::start(&mesh_a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("Mesh_a", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let alias_at_a_socket_it_left_counts: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_not_ready_at("r1", Some(MOVED.into()));
        let left = state.read()["r1"].clone();
        confirm(&state, &left, "g", ELSEWHERE);
        members.pod_ready("r1", MOVED.into());
        let g = state.read()["g"].clone();
        let pending = Probe::start(&g, &state.read(), "m");
        members.pod_deleted("r1");
        let reply = answer("g", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    let newer_discovery_over_a_repeated_termination_stands: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_terminating("r1", Some(POD.into()));
        let newer = NodeState {
            version: 9,
            ..entry("r1", POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![newer.clone()]);
        members.pod_terminating("r1", Some(MOVED.into()));
        let held = state.read()["r1"].clone();
        held == newer
    };
    let pod_report_of_name_answered_as_stands: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "r2", ELSEWHERE);
        let leave = NodeState {
            version: 6,
            ..entry("r2", ELSEWHERE, NodeStatus::Leaving, None)
        };
        gossip(&state, "m").merge_state(vec![leave]);
        members.pod_terminating("r1", Some(POD.into()));
        members.pod_ready("r2", ELSEWHERE.into());
        let reported = |state: &ClusterState| {
            restart_targets(&state.read(), "m")
                .find(|(held, _)| held.name == "r2")
                .map(|(held, _)| held.clone())
        };
        let Some(target) = reported(&state) else {
            return false;
        };
        let pending = Probe::start(&target, &state.read(), "m");
        members.pod_deleted("r1");
        let failed = Write::Retire {
            probe: &pending,
            answered: None,
        };
        write_member(&mut state.write(), "m", failed);
        reported(&state).is_some()
    };
    let member_joined_at_terminating_socket_void: Row = || {
        let (state, members, _) = watched_pod();
        members.pod_terminating("r1", Some(POD.into()));
        let seed = entry("init_peer", POD, NodeStatus::Suspected, None);
        let join = Probe::join(&seed, &state.read(), "m");
        let joined = answer("a", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &join, &joined).expect("joined");
        let a = state.read()["a"].clone();
        let pending = Probe::start(&a, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("a", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let another_members_leave_at_its_discovery_counts: Row = || {
        let state = table(&[
            &entry("m", OWN, NodeStatus::Alive, None),
            &entry("b", ELSEWHERE, NodeStatus::Alive, None),
        ]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_not_ready_at("r1", Some(POD.into()));
        let discovery = entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""));
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        let pending = Probe::start(&discovery, &state.read(), "m");
        members.pod_deleted("r1");
        let leave = answer("b", ELSEWHERE, NodeStatus::Leaving);
        GossipController::record_in_table(&state, "m", &pending, &leave).is_some()
    };
    let name_holding_a_newline_void: Row = || {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "blue\nwest", ELSEWHERE);
        let member = state.read()["blue\nwest"].clone();
        let pending = Probe::start(&member, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("blue\nwest", ELSEWHERE, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &late).is_none()
    };
    let wrong: Vec<&str> = [
        ("a discovery elsewhere over termination", elsewhere_stands),
        (
            "a discovery elsewhere over a replacement not ready",
            elsewhere_stands_a_replacement_not_ready,
        ),
        (
            "a newer discovery where a termination withdrew a member",
            newer_discovery_at_withdrawn_member_stands,
        ),
        (
            "a socket left for this node's own",
            socket_left_for_own_void,
        ),
        (
            "an address the pod's member moved from",
            moved_members_left_address_counts,
        ),
        (
            "a discovery elsewhere over a socketless termination",
            socketless_termination_stands,
        ),
        ("an alias at a socket the pod left", left_socket_alias_ends),
        ("a joined member's address", joined_member_address_void),
        (
            "a member a termination withdrew elsewhere",
            withdrawn_member_join_void,
        ),
        (
            "a probe of a pod first seen not ready",
            first_seen_not_ready,
        ),
        ("a join over a never-ready pod's end", never_ready_join_void),
        (
            "an address another pod's member left",
            reused_address_counts,
        ),
        ("an alias of a pod never ready here", never_ready_alias_ends),
        (
            "another name at its member's address",
            another_name_at_members_address_counts,
        ),
        (
            "a restart of a name it answered as",
            restart_of_name_answered_at_socket_void,
        ),
        ("an alias under its name elsewhere", alias_elsewhere_ends),
        (
            "a probe of its name answered as another",
            probe_of_its_name_answered_as_another_void,
        ),
        (
            "a successor's name at a terminating pod's socket",
            successors_name_at_terminating_socket_counts,
        ),
        (
            "a member joined at its socket while it terminates",
            member_joined_at_terminating_socket_void,
        ),
        (
            "a name its successor answers as since",
            name_its_successor_answers_as_counts,
        ),
        (
            "a name answered before a successor was seen",
            name_answered_before_a_successor_stays,
        ),
        (
            "another member's leave at its discovery elsewhere",
            another_members_leave_at_its_discovery_counts,
        ),
        (
            "a pod report of a name it answered as",
            pod_report_of_name_answered_as_stands,
        ),
        ("a name holding a newline", name_holding_a_newline_void),
        (
            "a socket it left before terminating at a new one",
            vacated_socket_counts,
        ),
        (
            "an alias bound before the watch saw it, at its removal",
            alias_before_the_watch_ends_at_removal,
        ),
        (
            "an alias it yielded to a successor",
            alias_yielded_to_a_successor_counts,
        ),
        (
            "an alias bound before the watch saw it, past a port change",
            alias_past_a_port_change_ends_at_removal,
        ),
        (
            "a newer discovery where it terminated, as it terminates at a new socket",
            newer_discovery_over_a_repeated_termination_stands,
        ),
        (
            "an alias bound at its socket since another pod's termination",
            alias_newer_than_a_terminating_claim_ends,
        ),
        (
            "an alias bound at a socket it had left",
            alias_at_a_socket_it_left_counts,
        ),
        (
            "an alias it yielded to a successor that then terminates",
            alias_yielded_to_a_successor_that_terminates_counts,
        ),
        (
            "an alias another pod confirmed since, then terminating",
            alias_another_pod_confirmed_since_counts,
        ),
        (
            "an alias another pod confirmed since, terminated before the watch",
            alias_another_pod_confirmed_before_the_watch_counts,
        ),
        (
            "an alias it confirmed after another pod's claim",
            alias_confirmed_after_another_pods_claim_ends,
        ),
        (
            "an alias bound at a socket it reaches later",
            alias_bound_where_it_arrives_later_ends,
        ),
        (
            "an alias bound mid-dial at the socket it then left",
            alias_bound_mid_dial_before_a_move_ends,
        ),
        (
            "an alias bound at a socket it left, ended by the namesake there",
            alias_at_a_socket_it_left_ends_with_the_namesake_there,
        ),
        (
            "an alias a restart of its discovery answers as again",
            alias_a_restart_answers_again_ends,
        ),
        (
            "an alias credited to a socketless pod, ended by the namesake there",
            alias_a_socketless_pod_was_credited_ends_with_the_namesake_there,
        ),
        (
            "an alias of a namesake that took the name, then went",
            alias_of_a_promoted_namesake_ends_with_it,
        ),
        (
            "an alias credited to a socketless pod, past a new pod's answer there",
            alias_a_socketless_pod_was_credited_counts_past_a_new_answer,
        ),
        (
            "an alias credited away from the pod's sight, past a new pod's answer there",
            alias_credited_away_from_the_sight_counts_past_a_new_answer,
        ),
        (
            "an alias past a new pod's answer, at another namesake's end there",
            alias_past_a_new_answer_counts_past_another_namesakes_end_there,
        ),
        (
            "an alias past a new pod's answer, at a namesake's end there",
            alias_past_a_new_answer_counts_past_a_namesakes_end_there,
        ),
        (
            "an alias past a new pod's answer, past a namesake taking the name there",
            alias_past_a_new_answer_counts_past_a_namesake_taking_the_name_there,
        ),
        (
            "an alias a waiting namesake confirmed, past a vacated discovery's answer there",
            alias_a_namesake_confirmed_ends_with_it_past_a_vacated_discoverys_answer,
        ),
        (
            "an alias answered after the probed pod returns mid-dial",
            alias_answered_after_probed_pod_returns_mid_dial_ends_with_it,
        ),
        (
            "an alias at a socket the pod left, once it comes back there",
            alias_at_a_socket_it_comes_back_to_ends_with_it,
        ),
        (
            "an alias a waiting namesake confirmed, past another pod seen there",
            alias_a_namesake_confirmed_ends_with_it_past_another_pod_there,
        ),
        (
            "an alias a waiting namesake confirmed, past another pod's answer there",
            alias_a_namesake_confirmed_ends_past_another_pods_answer_there,
        ),
        (
            "an alias a replacement returned to after moving away",
            alias_a_replacement_returns_to_counts,
        ),
        (
            "an alias credited to a socketless pod, past a new answer before the watch",
            alias_a_socketless_pod_was_credited_counts_past_an_answer_before_the_watch,
        ),
        (
            "an alias it confirmed, past another pod's answer at its socket",
            alias_past_another_pods_answer_at_its_socket_ends,
        ),
        (
            "an alias it confirmed, past an answer at its socket as it terminates",
            alias_past_an_answer_at_its_socket_as_it_terminates_ends,
        ),
    ]
    .into_iter()
    .filter(|(_, holds)| !holds())
    .map(|(case, _)| case)
    .collect();
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn a_reply_is_checked_against_the_pod_ends_kept_across_their_wrap_and_refused_past_them() {
    const JOINED: &str = "10.3.0.1:7100";
    let accepted = |ends_before: u8, ends_after: u8, last_at_joined: bool| {
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        let end_pods = |from: u8, count: u8| {
            for n in from..from + count {
                let name = format!("x{n}");
                members.pod_ready(&name, format!("10.2.0.{n}:7100"));
                members.pod_deleted(&name);
            }
        };
        end_pods(0, ends_before);
        let seed = entry("init_peer", JOINED, NodeStatus::Suspected, None);
        let pending = Probe::join(&seed, &state.read(), "m");
        end_pods(ends_before, ends_after);
        if last_at_joined {
            members.pod_ready("x", JOINED.into());
            members.pod_deleted("x");
        }
        let reply = answer("j", JOINED, NodeStatus::Alive);
        GossipController::record_in_table(&state, "m", &pending, &reply).is_some()
    };
    assert!(accepted(40, 64, false), "64 other pods' ends, wrapped");
    assert!(
        !accepted(40, 30, true),
        "an end at the dialled socket, wrapped"
    );
    assert!(!accepted(0, 65, false), "more pod ends than are kept");
}

/// A pod this node's watch never saw ready claims no peer's discovery of its name.
#[test]
fn a_never_ready_pods_end_leaves_a_peers_discovery_elsewhere() {
    let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
    let members = MemberTable::new(Arc::clone(&state), "m");
    members.pod_not_ready_at("r1", None);
    let discovery = entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""));
    gossip(&state, "m").merge_state(vec![discovery.clone()]);
    members.pod_replaced("r1");
    assert_eq!(state.read()["r1"], discovery);
}

/// A peer's suspicion of the old pod's member, at that version, stays a verdict.
#[test]
fn a_suspicion_at_a_retired_discoverys_version_leaves_it_down() {
    let (state, members, _) = watched_pod();
    members.pod_replaced("r1");
    assert_eq!(
        state.read()["r1"].status(),
        NodeStatus::Down,
        "a replacement writes the retirement"
    );
    members.pod_not_ready_at("r1", None);
    members.pod_deleted("r1");
    let down = state.read()["r1"].clone();
    assert_eq!(down.status(), NodeStatus::Down);
    let suspected = NodeState {
        version: down.version,
        ..entry("r1", POD, NodeStatus::Suspected, None)
    };
    gossip(&state, "m").merge_state(vec![suspected]);
    assert_eq!(state.read()["r1"], down);
}

/// Whatever the new pod shows, no late reply of the old pod ends the member.
#[test]
fn a_replacement_retires_the_old_pods_discovery_and_voids_its_probes() {
    use NodeStatus::{Alive, Down, Leaving, Suspected};

    type Sight = fn(&MemberTable);
    let ready: Sight = |members| drop(members.pod_ready("r1", POD.into()));
    let not_ready: Sight = |members| drop(members.pod_not_ready_at("r1", None));
    let mut wrong = Vec::new();
    for (answered, (shows, sight), expected) in [
        (false, ("not ready", not_ready), Down),
        (false, ("ready", ready), Alive),
        (true, ("not ready", not_ready), Suspected),
        (true, ("ready", ready), Alive),
    ] {
        let (state, members, pod) = watched_pod();
        if answered {
            confirm(&state, &pod, "r1", POD);
        }
        let held = state.read()["r1"].clone();
        let pending = Probe::start(&held, &state.read(), "m");
        members.pod_replaced("r1");
        sight(&members);
        let late = answer("r1", POD, Leaving);
        let recorded = GossipController::record_in_table(&state, "m", &pending, &late);
        let status = state.read()["r1"].status();
        if recorded.is_some() || status != expected {
            wrong.push(format!("answered {answered}, new pod {shows}: {status:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A probe sent while the old pod was not ready gives no verdict on its replacement:
/// neither its late reply nor its failure counts.
#[test]
fn a_replacement_voids_a_probe_sent_while_the_old_pod_was_not_ready() {
    let (state, members, pod) = watched_pod();
    confirm(&state, &pod, "r1", POD);
    members.pod_not_ready_at("r1", None);
    let held = state.read()["r1"].clone();
    let pending = Probe::start(&held, &state.read(), "m");
    members.pod_replaced("r1");
    members.pod_ready("r1", POD.into());
    assert!(
        pending.failure_voided(&state.read(), "m"),
        "the old pod's failure counts"
    );
    let late = answer("r1", POD, NodeStatus::Leaving);
    assert!(GossipController::record_in_table(&state, "m", &pending, &late).is_none());
    assert_ne!(state.read()["r1"].status(), NodeStatus::Leaving);
    let next = Probe::start(&held, &state.read(), "m");
    assert!(
        !next.failure_voided(&state.read(), "m"),
        "a probe sent since is voided"
    );
}

/// Another gateway can hold a new pod at the same version as this node's Down one.
#[test]
fn a_late_deletion_leaves_a_down_discovery_at_its_version() {
    let (state, members, _) = watched_pod();
    members.pod_deleted("r1");
    let down = state.read()["r1"].clone();
    assert_eq!(down.status(), NodeStatus::Down);
    members.pod_deleted("r1");
    assert_eq!(state.read()["r1"], down);

    let confirmed = NodeState {
        version: down.version,
        ..entry("r1", POD, NodeStatus::Alive, None)
    };
    let other = table(&[&entry("b", ELSEWHERE, NodeStatus::Alive, None), &confirmed]);
    gossip(&other, "b").merge_state(vec![state.read()["r1"].clone()]);
    assert_eq!(other.read()["r1"], confirmed);
}

/// Under any name and at the final removal too.
#[test]
fn a_pods_end_voids_a_restart_probe_of_the_member_it_answered_as() {
    use NodeStatus::{Alive, Leaving};

    type End = fn(&MemberTable);
    let deleted: End = |members| drop(members.pod_deleted("r1"));
    let replaced: End = |members| members.pod_replaced("r1");
    let terminating: End = |members| drop(members.pod_terminating("r1", Some(POD.into())));
    let leave = NodeState {
        version: 6,
        ..entry("Mesh_a", ELSEWHERE, Leaving, None)
    };
    let mut wrong = Vec::new();
    for (case, ends) in [
        ("deleted", &[deleted][..]),
        ("removed after it terminated", &[terminating, deleted][..]),
        ("replaced", &[replaced][..]),
    ] {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "Mesh_a", ELSEWHERE);
        gossip(&state, "m").merge_state(vec![leave.clone()]);
        let (last, earlier) = ends.split_last().expect("an end");
        for end in earlier {
            end(&members);
        }
        gossip(&state, "m").merge_state(vec![entry("Mesh_a", MOVED, Alive, None)]);
        let target = restart_targets(&state.read(), "m")
            .find(|(held, _)| held.name == "Mesh_a")
            .map(|(held, address)| NodeState {
                address: address.to_string(),
                ..held.clone()
            })
            .expect("a peer's report of a restart at the pod's socket");
        let pending = Probe::start(&target, &state.read(), "m");
        last(&members);
        let late = answer("Mesh_a", MOVED, Alive);
        if GossipController::record_in_table(&state, "m", &pending, &late).is_some() {
            wrong.push(case);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A pod's end voids the probes of the member its discovery answered as before the watch
/// saw the pod, though a peer's discovery elsewhere took the pod's name since.
#[test]
fn a_pods_end_voids_probes_of_the_member_its_discovery_answered_as_before_its_watch() {
    type Sight = fn(&MemberTable);
    let ready: Sight = |members| drop(members.pod_ready("r1", POD.into()));
    let not_ready: Sight = |members| drop(members.pod_not_ready_at("r1", Some(POD.into())));
    let elsewhere = NodeState {
        version: 9,
        ..entry("r1", MOVED, NodeStatus::Alive, Some(""))
    };
    let mut wrong = Vec::new();
    for (case, sight, moved) in [
        ("ready", ready, false),
        ("ready, then moved by a peer", ready, true),
        ("not ready", not_ready, false),
        ("not ready, then moved by a peer", not_ready, true),
    ] {
        let discovery = entry("r1", POD, NodeStatus::Alive, Some(""));
        let state = table(&[&entry("m", OWN, NodeStatus::Alive, None), &discovery]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        confirm(&state, &discovery, "Mesh_a", ELSEWHERE);
        sight(&members);
        if moved {
            gossip(&state, "m").merge_state(vec![elsewhere.clone()]);
        }
        let member = state.read()["Mesh_a"].clone();
        let pending = Probe::start(&member, &state.read(), "m");
        members.pod_deleted("r1");
        let late = answer("Mesh_a", ELSEWHERE, NodeStatus::Leaving);
        if GossipController::record_in_table(&state, "m", &pending, &late).is_some() {
            wrong.push(case);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A termination reported again ends only what is at the socket it carries, a member too.
#[test]
fn a_termination_reported_again_ends_a_member_at_the_socket_it_carries_alone() {
    use NodeStatus::{Alive, Down};

    for (carried, status) in [(MOVED, Alive), (ELSEWHERE, Down)] {
        let (state, members, pod) = watched_pod();
        confirm(&state, &pod, "r1", POD);
        members.pod_terminating("r1", None);
        let back = NodeState {
            version: 20,
            ..entry("r1", ELSEWHERE, Alive, None)
        };
        gossip(&state, "m").merge_state(vec![back]);
        members.pod_terminating("r1", Some(carried.into()));
        assert_eq!(state.read()["r1"].status(), status, "{carried}");
    }
}

/// A restart probe that a Down discovery's socket answers under another name binds the
/// alias there alone: the socket is probed again once that member is gone, another at once.
#[test]
fn a_restart_answered_under_another_name_binds_a_down_discoverys_alias() {
    use NodeStatus::{Alive, Down, Leaving};

    let (state, _members, _) = watched_pod();
    let verdict = NodeState {
        version: 6,
        ..entry("r1", POD, Down, Some("Mesh_a"))
    };
    gossip(&state, "m").merge_state(vec![verdict]);
    let (held, address) = restart_targets(&state.read(), "m")
        .find(|(held, _)| held.name == "r1")
        .map(|(held, address)| (held.clone(), address.to_string()))
        .expect("the pod's report of its socket");
    let target = NodeState { address, ..held };
    let probe = Probe::start(&target, &state.read(), "m");
    let reply = answer("Mesh_a", ELSEWHERE, Alive);
    GossipController::record_in_table(&state, "m", &probe, &reply).expect("a new member");
    assert_eq!(state.read()["r1"].metadata[DISCOVERED], b"Mesh_a");

    // The alias holds back the reports at its own socket alone.
    let elsewhere = NodeState {
        version: 1,
        ..entry("r1", ANOTHER_POD, Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![elsewhere]);
    let targets: Vec<String> = restart_targets(&state.read(), "m")
        .filter(|(held, _)| held.name == "r1")
        .map(|(_, at)| at.to_owned())
        .collect();
    assert_eq!(targets, [ANOTHER_POD]);

    let leave = NodeState {
        version: 9,
        ..entry("Mesh_a", ELSEWHERE, Leaving, None)
    };
    gossip(&state, "m").merge_state(vec![leave]);
    let again =
        restart_targets(&state.read(), "m").any(|(held, at)| held.name == "r1" && at == POD);
    assert!(again);
}

/// A pod's restart report answered under another name away from the held discovery stays
/// suppressed only while that responder lives, and probes again once it goes Down.
#[test]
fn a_restart_report_survives_an_answer_under_another_name_away_from_the_held_discovery() {
    use NodeStatus::{Alive, Down};

    let (state, _members, pod) = watched_pod();
    confirm(&state, &pod, "old", ELSEWHERE);
    let newer = NodeState {
        version: 9,
        ..entry("r1", ELSEWHERE, Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![newer.clone()]);
    confirm(&state, &newer, "old", MOVED);
    let (held, address) = restart_targets(&state.read(), "m")
        .find(|(held, at)| held.name == "r1" && *at == POD)
        .map(|(held, address)| (held.clone(), address.to_string()))
        .expect("the pod's report at POD");
    let target = NodeState { address, ..held };
    let probe = Probe::start(&target, &state.read(), "m");
    let reply = answer("old", MOVED, Alive);
    GossipController::record_in_table(&state, "m", &probe, &reply).expect("old answered");
    assert!(
        !restart_targets(&state.read(), "m").any(|(held, at)| held.name == "r1" && at == POD),
        "suppressed while old is live"
    );
    let down = NodeState {
        version: state.read()["old"].version + 1,
        ..entry("old", MOVED, Down, None)
    };
    gossip(&state, "m").merge_state(vec![down]);
    let (held, address) = restart_targets(&state.read(), "m")
        .find(|(held, at)| held.name == "r1" && *at == POD)
        .map(|(held, address)| (held.clone(), address.to_string()))
        .expect("POD is probeable again once old is Down");
    let retry_target = NodeState { address, ..held };
    let retry = Probe::start(&retry_target, &state.read(), "m");
    let back = answer("r1", POD, Alive);
    let restored = GossipController::record_in_table(&state, "m", &retry, &back)
        .expect("r1 confirmed on retry");
    assert_eq!((restored.status(), restored.address.as_str()), (Alive, POD));
}

/// An alias at one socket leaves a restart probe at another to its own entry.
#[test]
fn a_restart_at_another_socket_counts_though_the_aliass_member_changed() {
    use NodeStatus::{Alive, Down};

    let (state, _members, _) = watched_pod();
    let verdict = NodeState {
        version: 6,
        ..entry("r1", POD, Down, Some("Mesh_a"))
    };
    gossip(&state, "m").merge_state(vec![verdict]);
    let (held, address) = restart_targets(&state.read(), "m")
        .find(|(held, _)| held.name == "r1")
        .map(|(held, address)| (held.clone(), address.to_string()))
        .expect("the pod's report of its socket");
    let target = NodeState { address, ..held };
    let probe = Probe::start(&target, &state.read(), "m");
    let reply = answer("Mesh_a", ELSEWHERE, Alive);
    GossipController::record_in_table(&state, "m", &probe, &reply).expect("a new member");
    let elsewhere = NodeState {
        version: 1,
        ..entry("r1", ANOTHER_POD, Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![elsewhere]);
    let (held, address) = restart_targets(&state.read(), "m")
        .find(|(held, _)| held.name == "r1")
        .map(|(held, address)| (held.clone(), address.to_string()))
        .expect("the report at another socket");
    let target = NodeState { address, ..held };
    let probe = Probe::start(&target, &state.read(), "m");
    let moved = NodeState {
        version: 3,
        ..entry("Mesh_a", ELSEWHERE, Alive, None)
    };
    gossip(&state, "m").merge_state(vec![moved]);
    let reply = answer("r1", ANOTHER_POD, Alive);
    assert!(GossipController::record_in_table(&state, "m", &probe, &reply).is_some());
}

/// Gossip carries no pod UID, so only this node's own probe binds an alias.
#[test]
fn a_peers_verdict_keeps_the_alias_held_at_its_socket() {
    use NodeStatus::{Alive, Down};

    let own = entry("m", OWN, Alive, None);
    let holding = |status, mark| table(&[&own, &entry("r1", POD, status, mark)]);
    let rows = [
        ("nothing", table(&[&own]), Some("")),
        ("a ready pod", holding(Alive, Some("")), Some("")),
        ("the same alias", holding(Down, Some("old")), Some("old")),
        ("another alias", holding(Down, Some("new")), Some("new")),
        ("a member's word", holding(Alive, None), None),
    ];
    let stale = NodeState {
        version: 6,
        ..entry("r1", POD, Down, Some("old"))
    };
    for (held, state, alias) in rows {
        assert!(
            gossip(&state, "m").merge_state(vec![stale.clone()]),
            "{held}"
        );
        let stored = state.read()["r1"].metadata.get(DISCOVERED).cloned();
        assert_eq!(stored.as_deref(), alias.map(str::as_bytes), "{held}");
    }
}

/// A peer's verdict on a member it confirmed carries no alias key, and keeps the held one.
#[test]
fn a_members_verdict_keeps_the_alias_held_at_its_socket() {
    use NodeStatus::{Alive, Down};

    let own = entry("m", OWN, Alive, None);
    let rows = [(Some(""), None), (Some("old"), Some("old")), (None, None)];
    let verdict = NodeState {
        version: 6,
        ..entry("r1", POD, Down, None)
    };
    for (held, alias) in rows {
        let state = table(&[&own, &entry("r1", POD, Down, held)]);
        assert!(
            gossip(&state, "m").merge_state(vec![verdict.clone()]),
            "{held:?}"
        );
        let stored = state.read()["r1"].metadata.get(DISCOVERED).cloned();
        assert_eq!(stored.as_deref(), alias.map(str::as_bytes), "{held:?}");
    }
}

/// A relist can move the pod while the old socket still answers.
#[test]
fn a_late_reply_leaves_an_entry_that_moved_while_the_probe_ran() {
    use NodeStatus::{Alive, Down};

    let own = entry("m", OWN, Alive, None);
    let pod = entry("r1", POD, Alive, Some(""));
    let down = entry("r1", POD, Down, None);
    for (probed, socket) in [(&pod, ELSEWHERE), (&pod, POD), (&down, POD)] {
        let state = table(&[&own, probed]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        if probed.status() == Down {
            let report = entry("r1", POD, Alive, None);
            gossip(&state, "m").merge_state(vec![report]);
            assert!(Probe::can_relay(&state.read(), "m", probed));
        }
        let probe = Probe::start(probed, &state.read(), "m");
        if socket == POD {
            members.pod_deleted("r1");
        }
        let (_, moved) = members.pod_ready("r1", socket.into()).expect("replacement");
        assert_eq!(moved.address, socket);
        let reply = answer("r1", POD, Alive);
        assert!(GossipController::record_in_table(&state, "m", &probe, &reply).is_none());
        assert_eq!(state.read()["r1"], moved);

        let fresh = Probe::start(&moved, &state.read(), "m");
        let reply = answer("r1", socket, Alive);
        let confirmed = GossipController::record_in_table(&state, "m", &fresh, &reply)
            .expect("a fresh reply confirms the replacement");
        assert!(!crate::is_discovered(&confirmed));
    }
}

#[test]
fn a_failed_pod_probe_keeps_the_confirmed_name_and_address() {
    use NodeStatus::{Alive, Down, Suspected};

    let pod = entry("r1", POD, Alive, Some(""));
    let missed = GossipController::probe_verdict(&pod, &pod).expect("first miss");
    let down = GossipController::probe_verdict(&missed, &missed).expect("second miss");
    for (advertised, expected) in [
        (POD, [(Suspected, 6), (Down, 7)]),
        (ELSEWHERE, [(Alive, 5), (Alive, 5)]),
    ] {
        let state = table(&[&pod]);
        let probe = Probe::start(&pod, &state.read(), "m");
        let reply = answer("r1", advertised, Alive);
        let word = GossipController::record_in_table(&state, "m", &probe, &reply)
            .expect("confirmed member");
        assert_eq!(
            GossipController::probe_verdict(&word, &pod),
            None,
            "the member answered while another probe of the pod was pending"
        );
        for (verdict, (status, version)) in [&missed, &down].into_iter().zip(expected) {
            gossip(&state, "m").merge_state(vec![verdict.clone()]);
            let want = NodeState {
                version,
                ..entry("r1", advertised, status, None)
            };
            assert_eq!(state.read()["r1"], want, "{advertised} {verdict:?}");
        }
    }
}

/// This node protects its name and socket and raises its version past a peer's later one.
#[tokio::test(start_paused = true)]
async fn this_nodes_own_entry_moves_by_its_own_writes_alone() {
    use NodeStatus::{Alive, Down, Leaving, Suspected};

    let address: SocketAddr = OWN.parse().unwrap();
    let (_server, handler) = MeshServerBuilder::new("m".into(), address, address, vec![]).build();
    let state = Arc::clone(&handler.state);
    let own = state.read()["m"].clone();
    let members = MemberTable::new(Arc::clone(&state), "m");
    let later = NodeState {
        version: 7,
        ..entry("m", ELSEWHERE, Suspected, None)
    };
    let raised = NodeState {
        version: 8,
        ..own.clone()
    };
    gossip(&state, "m").merge_state(vec![NodeState {
        version: 0,
        ..later.clone()
    }]);
    assert_eq!(state.read()["m"], own, "a peer's earlier version");
    members.pod_ready("m", ELSEWHERE.to_string());
    assert_eq!(state.read()["m"], own, "its pod ready elsewhere");
    members.pod_not_ready_at("m", None);
    assert_eq!(state.read()["m"], own, "its pod not ready");
    members.pod_deleted("m");
    assert_eq!(state.read()["m"], own, "its pod deleted");
    let probe = Probe::start(&own, &state.read(), "m");
    GossipController::record_in_table(&state, "m", &probe, &answer("m", ELSEWHERE, Leaving));
    assert_eq!(state.read()["m"], own, "an answer under its name");
    members.pod_ready("r9", OWN.to_string());
    let pod = entry("r9", OWN, Alive, Some(""));
    gossip(&state, "m").merge_state(vec![pod]);
    assert!(
        !state.read().contains_key("r9"),
        "a ready pod at its address"
    );
    gossip(&state, "m").merge_state(vec![later, entry("m", OWN, Down, None)]);
    assert_eq!(state.read()["m"], raised, "a peer's later version");
    handler.graceful_shutdown().await.expect("leaves");
    let leaving = NodeState {
        status: Leaving as i32,
        version: 9,
        ..raised
    };
    assert_eq!(state.read()["m"], leaving, "its leave");
}

/// During a rolling upgrade an older gateway, which has no rule, takes a
/// newer one's ready pod over a member's word; the member, probed by it,
/// raises its own word past the pod's, and every table takes that word.
#[test]
fn a_ready_pod_an_older_gateway_took_gives_way_to_its_members_raised_word() {
    use NodeStatus::Alive;

    let word = NodeState {
        version: 3,
        ..entry("r1", POD, Alive, None)
    };
    let older = table(&[&word]);
    let pod = peers_entry(|peer, _| {
        MemberTable::new(Arc::clone(peer), "w").pod_ready("r1", POD.to_string());
    });
    older.write().insert("r1".to_string(), pod.clone());
    let newer = table(&[&word]);
    gossip(&newer, "n").merge_state(vec![pod]);
    assert_eq!(
        newer.read()["r1"],
        word,
        "the newer gateway refuses the pod"
    );

    let member = table(&[&word]);
    let older_table: Vec<_> = older.read().values().cloned().collect();
    gossip(&member, "r1").merge_state(older_table);
    let raised = member.read()["r1"].clone();
    gossip(&newer, "n").merge_state(vec![raised.clone()]);
    if raised.version > older.read()["r1"].version {
        older.write().insert("r1".to_string(), raised.clone());
    }
    assert_eq!(
        (newer.read()["r1"].clone(), older.read()["r1"].clone()),
        (raised.clone(), raised),
        "both hold the member's raised word"
    );
}

/// The name a socket answered as before the watch first saw the terminating pod there
/// ends with the pod, for probes sent before that sight and after it.
#[test]
fn a_name_answered_at_a_socket_first_seen_while_terminating_ends_with_the_pod() {
    use NodeStatus::{Alive, Leaving};

    let mut wrong = Vec::new();
    for (case, probed_before_the_sight) in [("before", true), ("after", false)] {
        let state = table(&[&entry("m", OWN, Alive, None)]);
        let members = MemberTable::new(Arc::clone(&state), "m");
        members.pod_terminating("r1", None);
        let discovery = entry("r1", POD, Alive, Some(""));
        gossip(&state, "m").merge_state(vec![discovery.clone()]);
        confirm(&state, &discovery, "Mesh_a", ELSEWHERE);
        let member = state.read()["Mesh_a"].clone();
        let mut pending = None;
        if probed_before_the_sight {
            pending = Some(Probe::start(&member, &state.read(), "m"));
        }
        members.pod_terminating("r1", Some(POD.into()));
        let pending = pending.unwrap_or_else(|| Probe::start(&member, &state.read(), "m"));
        members.pod_deleted("r1");
        let late = answer("Mesh_a", ELSEWHERE, Leaving);
        if GossipController::record_in_table(&state, "m", &pending, &late).is_some() {
            wrong.push(case);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A report that came again while a restart probe ran leaves its answer good to bind
/// the alias, as it leaves it good to count.
#[test]
fn a_restart_answer_binds_its_alias_though_its_report_came_again() {
    use NodeStatus::{Alive, Down};

    let retired = NodeState {
        version: 6,
        ..entry("r1", POD, Down, Some(""))
    };
    let state = table(&[&entry("m", OWN, Alive, None), &retired]);
    let report = entry("r1", POD, Alive, Some(""));
    gossip(&state, "m").merge_state(vec![report.clone()]);
    let target = restart_targets(&state.read(), "m")
        .find(|(held, _)| held.name == "r1")
        .map(|(held, address)| NodeState {
            address: address.to_string(),
            ..held.clone()
        })
        .expect("a peer's report of the pod's socket");
    let probe = Probe::start(&target, &state.read(), "m");
    gossip(&state, "m").merge_state(vec![report]);
    let reply = answer("Mesh_a", ELSEWHERE, Alive);
    GossipController::record_in_table(&state, "m", &probe, &reply).expect("a new member");
    assert_eq!(state.read()["r1"].metadata[DISCOVERED], b"Mesh_a");
}

/// A termination reported again at a socket the pod held already ends nothing there: a
/// newer discovery at it is another pod's.
#[test]
fn a_termination_reported_again_at_a_socket_it_held_leaves_a_newer_discovery_there() {
    use NodeStatus::Alive;

    let (state, members, _) = watched_pod();
    members.pod_terminating("r1", Some(POD.into()));
    members.pod_terminating("r1", Some(MOVED.into()));
    let successor = NodeState {
        version: 20,
        ..entry("r1", POD, Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![successor]);
    members.pod_terminating("r1", Some(POD.into()));
    assert_eq!(state.read()["r1"].status(), Alive);
}

/// A reply as this node, dialed before a pod's end under the probed name, retires nothing.
#[test]
fn a_reply_as_this_node_dialed_before_a_pods_end_retires_no_discovery() {
    let (state, members, _) = watched_pod();
    let discovery = NodeState {
        version: 9,
        ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![discovery]);
    let target = state.read()["r1"].clone();
    let pending = Probe::start(&target, &state.read(), "m");
    members.pod_deleted("r1");
    assert_eq!(state.read()["r1"], target, "an end at another socket");
    let own = answer("m", OWN, NodeStatus::Alive);
    GossipController::record_in_table(&state, "m", &pending, &own);
    assert_eq!(state.read()["r1"], target);
}

/// A peer's discovery of `r1` at `POD` answers as `old` while the watch sees `r1` at
/// `first_sight`; that pod goes, and a new `r1` at `POD` answers as `new`.
fn old_then_new_at_pod(first_sight: Option<&str>) -> Option<(ClusterState, MemberTable)> {
    let state = table(&[&entry("m", OWN, NodeStatus::Alive, None)]);
    let members = MemberTable::new(Arc::clone(&state), "m");
    members.pod_not_ready_at("r1", first_sight.map(str::to_owned));
    let discovery = NodeState {
        version: 9,
        ..entry("r1", POD, NodeStatus::Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![discovery.clone()]);
    confirm(&state, &discovery, "old", ELSEWHERE);
    members.pod_deleted("r1");
    let (_, pod) = members.pod_ready("r1", POD.into())?;
    confirm(&state, &pod, "new", MOVED);
    Some((state, members))
}

/// The restart probe of the member the waiting pod's discovery answered as.
fn restart_probe_of(state: &ClusterState, member: &str) -> NodeState {
    use NodeStatus::{Alive, Leaving};

    let leave = NodeState {
        version: 6,
        ..entry(member, ELSEWHERE, Leaving, None)
    };
    gossip(state, "m").merge_state(vec![leave]);
    gossip(state, "m").merge_state(vec![entry(member, MOVED, Alive, None)]);
    restart_targets(&state.read(), "m")
        .find(|(held, _)| held.name == member)
        .map(|(held, address)| NodeState {
            address: address.to_string(),
            ..held.clone()
        })
        .expect("a peer's report of a restart")
}

/// A waiting pod's end voids the probes of the member its discovery answered as, also
/// those sent while it terminated, so a late reply cannot restore it.
#[test]
fn a_waiting_pods_end_voids_a_restart_probe_of_the_member_its_discovery_answered_as() {
    for terminated_first in [false, true] {
        let (state, members, _) = watched_pod();
        let waiting = NodeState {
            version: 9,
            ..entry("r1", ANOTHER_POD, NodeStatus::Alive, Some(""))
        };
        gossip(&state, "m").merge_state(vec![waiting.clone()]);
        confirm(&state, &waiting, "Mesh_g", ELSEWHERE);
        if terminated_first {
            members.namesake_terminating("r1", vec![ANOTHER_POD.into()]);
        }
        let target = restart_probe_of(&state, "Mesh_g");
        let pending = Probe::start(&target, &state.read(), "m");
        members.namesake_ended("r1", vec![ANOTHER_POD.into()]);
        let late = answer("Mesh_g", MOVED, NodeStatus::Alive);
        let restored = GossipController::record_in_table(&state, "m", &pending, &late);
        assert!(restored.is_none(), "terminated first: {terminated_first}");
    }
}

/// A not-ready pod with no IP leaves a peer's discovery away from every socket its watch saw.
#[test]
fn a_pod_not_ready_with_no_ip_leaves_a_peers_discovery_elsewhere() {
    let (state, members, _) = watched_pod();
    let discovery = NodeState {
        version: 9,
        ..entry("r1", ELSEWHERE, NodeStatus::Alive, Some(""))
    };
    gossip(&state, "m").merge_state(vec![discovery.clone()]);
    members.pod_not_ready_at("r1", None);
    assert_eq!(state.read()["r1"], discovery);
}

/// A pod that answered as a member already leaving ends with that member's probes too.
#[test]
fn a_pods_end_voids_the_probes_of_a_leaving_member_it_answered_as() {
    let (state, members, pod) = watched_pod();
    let leave = NodeState {
        version: 6,
        ..entry("Mesh_a", ELSEWHERE, NodeStatus::Leaving, None)
    };
    gossip(&state, "m").merge_state(vec![leave.clone()]);
    let probe = Probe::start(&pod, &state.read(), "m");
    let reply = answer("Mesh_a", ELSEWHERE, NodeStatus::Leaving);
    GossipController::record_in_table(&state, "m", &probe, &reply);
    assert_eq!(state.read()["Mesh_a"], leave, "a leave already held");
    let target = restart_probe_of(&state, "Mesh_a");
    let pending = Probe::start(&target, &state.read(), "m");
    members.pod_deleted("r1");
    let late = answer("Mesh_a", MOVED, NodeStatus::Alive);
    let restored = GossipController::record_in_table(&state, "m", &pending, &late);
    assert!(restored.is_none());
}
