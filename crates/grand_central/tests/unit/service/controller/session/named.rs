//! The leases named for a session's gateway, which an arrival put out:
//! who tells them, and who tells none.

use super::*;

/// The lease a `Preempt` frame of `frame` names, with the frame's term and
/// the reason it states.
fn named_of(frame: proto::ControllerFrame) -> (u64, u64, String) {
    match frame.frame {
        Some(controller_frame::Frame::Preempt(named)) => (frame.term, named.lease_id, named.reason),
        other => panic!("a Preempt frame: {other:?}"),
    }
}

/// The leases the engine names for a session's gateway are told on the
/// session as `Preempt`: one frame a lease, in the order they were named,
/// under the session's term and with no reason. A lease named while no
/// session stood is told where one starts. Turns listed with them are told
/// first. Each frame written counts as a try sent, in the engine's counts.
#[tokio::test]
async fn a_session_tells_the_leases_named_for_its_gateway() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    turns.tell_named(41);
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;
    let ahead = named_of(session.frame().await);
    assert_eq!(ahead, (1, 41, String::new()), "named ahead of the session");

    turns.tell_named(42);
    turns.tell(7);
    turns.tell_named(43);
    let first = session.frame().await;
    let told_turns = matches!(
        &first.frame,
        Some(controller_frame::Frame::Turns(turns)) if turns.tickets == [7]
    );
    assert!(told_turns, "the turns go first: {first:?}");
    assert_eq!(named_of(session.frame().await), (1, 42, String::new()));
    assert_eq!(named_of(session.frame().await), (1, 43, String::new()));

    let tries = bed.store.with_snapshot(|world| world.front().tries());
    assert_eq!(tries, [3, 0, 0], "three frames left");
}

/// A session that speaks a version older than the first that takes
/// tickets is told no lease: a build of that age reads no such frame. What
/// the engine named for its gateway stays listed.
#[tokio::test]
async fn a_session_of_an_older_version_is_told_no_named_lease() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    turns.tell_named(41);
    let mut session = open(bed.addr).await;
    let mut offered = hello(GATEWAY);
    if let Some(Frame::Hello(hello)) = offered.frame.as_mut() {
        (hello.protocol_min, hello.protocol_max) = (2, 2);
    }
    session.send(offered).await;
    let welcome = session.frame().await;
    let welcomed = matches!(welcome.frame, Some(controller_frame::Frame::Welcome(_)));
    assert!(welcomed, "{welcome:?}");
    let silent = timeout(Duration::from_millis(100), session.answers.message()).await;
    assert!(silent.is_err(), "no frame behind the Welcome: {silent:?}");
    assert_eq!(turns.take_named(), [41], "it stays listed");
}

/// A replica that leads no more tells no lease. A lease named behind a
/// fence that closed ends the session as a frame would: the `NotLeader`
/// goes first, and the lease stays listed.
#[tokio::test]
async fn a_lease_named_under_a_closed_fence_is_not_told() {
    let mut bed = bed(PATIENT).await;
    bed.leads(1);
    let turns = bed.shared.turned_of(told(GATEWAY).gateway());
    let mut session = open(bed.addr).await;
    session.welcomed(1).await;

    // The lease is given up and no step is published: the session learns
    // of the closed fence at the list's word alone.
    assert!(bed.elector.release().expect("the release"));
    turns.tell_named(41);
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
    assert_eq!(session.status().await, (Code::Aborted, ENDED.to_owned()));
    assert_eq!(turns.take_named(), [41], "it stays listed");
}

/// A gateway's list takes 1,024 named leases at the most while no session
/// takes them. A lease named past them is told to nobody, and the list
/// says so: its engine counts such a name as one that no frame carried.
/// The list takes leases again behind a session's take.
#[test]
fn a_gateways_list_takes_a_bound_of_named_leases() {
    let turns = Turned::default();
    let took = (0..1_030).filter(|lease| turns.tell_named(*lease)).count();
    assert_eq!(took, 1_024, "the list took the first 1,024 names");
    let named = turns.take_named();
    assert_eq!((named.len(), named[0], named[1_023]), (1_024, 0, 1_023));
    assert!(turns.tell_named(2_000), "room again behind a take");
    assert_eq!(turns.take_named(), [2_000]);
}
