use std::net::SocketAddr;

use super::*;
use crate::tests::test_utils::node_state;

/// The transition line every writer of the membership shares: the member,
/// its status, the version and the cause the writer names.
#[test]
fn a_member_transition_line_names_the_member_its_status_the_version_and_the_cause() {
    let entry = NodeState {
        name: "r1".to_string(),
        address: "10.1.0.1:7100".to_string(),
        status: NodeStatus::Suspected as i32,
        version: 3,
        metadata: Default::default(),
    };
    assert_eq!(
        member_transition_line(
            &entry,
            format_args!("a peer's table; was {:?}", NodeStatus::Alive)
        ),
        "Member r1 is Suspected at version 3 (a peer's table; was Alive)"
    );
    assert_eq!(
        member_transition_line(&entry, "joined this node's table"),
        "Member r1 is Suspected at version 3 (joined this node's table)"
    );
}

#[test]
fn a_pod_trace_reads_back_each_socket_and_name_as_written() {
    let sockets = vec!["10.1.0.1:7100".to_owned(), String::new()];
    let names = vec!["blue\nwest".to_owned(), "r 1".to_owned()];
    let written = PodTrace {
        sockets: sockets.clone(),
        names: names.clone(),
    }
    .bytes();
    let read = PodTrace::read(&written).map(|trace| (trace.sockets, trace.names));
    assert_eq!(read, Some((sockets, names)));
}

/// Each row: a claim, and its pods and discoveries after `r1`, queued at `QUEUED`, takes `AT`.
#[test]
fn a_promoted_pod_takes_its_claims_confirmed_since_it_waited_and_unties_the_rest() {
    const AT: &str = "10.1.0.2:7100";
    const QUEUED: u64 = 10;
    let texts =
        |names: &[&str]| -> Vec<String> { names.iter().copied().map(str::to_owned).collect() };
    let claim = |socket: &str, mark: u64, pods: &[&str], under: &[&str]| NameClaim {
        socket: socket.to_owned(),
        mark,
        pods: texts(pods),
        under: texts(under).into_iter().map(|name| (name, 0)).collect(),
    };
    let table = [
        (
            "confirmed-after",
            claim(AT, QUEUED + 1, &[], &["r1"]),
            Some((texts(&["r1"]), texts(&["r1"]))),
        ),
        (
            "confirmed-before",
            claim(AT, QUEUED - 1, &[], &["r1"]),
            None,
        ),
        (
            "also-another-discovery",
            claim(AT, QUEUED - 1, &[], &["r1", "r9"]),
            Some((texts(&[]), texts(&["r9"]))),
        ),
        (
            "at-another-socket",
            claim("10.1.0.5:7100", QUEUED - 1, &[], &["r1"]),
            Some((texts(&[]), texts(&["r1"]))),
        ),
        (
            "held-by-a-pod",
            claim(AT, QUEUED - 1, &["r9"], &["r1"]),
            Some((texts(&["r9"]), texts(&["r1"]))),
        ),
    ];
    let mut own = node_state("this-gateway", SocketAddr::from(([10, 1, 0, 3], 7100)));
    for (member, before, _) in &table {
        before.write(&mut own, member);
    }
    NameClaim::adopt(&mut own, "r1", AT, QUEUED);
    for (member, _, after) in table {
        let held = NameClaim::of(&own, member).map(|claim| {
            let discoveries: Vec<String> = claim.under.into_iter().map(|(name, _)| name).collect();
            (claim.pods, discoveries)
        });
        assert_eq!(held, after, "{member}");
    }
}

/// Every lock that writes the membership table writes through the rule,
/// `write_member`: no writer stands outside it.
#[test]
fn every_write_into_the_membership_table_goes_through_the_rule() {
    let files = [
        ("service.rs", include_str!("../../../src/service.rs")),
        ("membership.rs", include_str!("../../../src/membership.rs")),
        (
            "gossip_service.rs",
            include_str!("../../../src/gossip_service.rs"),
        ),
        (
            "gossip_controller.rs",
            include_str!("../../../src/gossip_controller.rs"),
        ),
    ];
    let mut outside = Vec::new();
    for (file, source) in files {
        let code = source.split("#[cfg(test)]").next().unwrap_or(source);
        let locks = code.matches("state.write()").count();
        let rules =
            code.matches("write_member(").count() - code.matches("fn write_member(").count();
        if locks == 0 || locks != rules {
            outside.push(format!(
                "{file}: {locks} write locks, {rules} through the rule"
            ));
        }
    }
    assert!(outside.is_empty(), "{outside:?}");
}
