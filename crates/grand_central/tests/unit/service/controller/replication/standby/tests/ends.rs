//! The name a stream's end says, and the take and term it is passed on
//! under: the ones the stream's frames stated, and nothing before a frame.

use std::sync::atomic::AtomicBool;

use super::{
    stream::{standing_by, Bed, FIVE},
    *,
};
use crate::service::controller::{
    replication::election::tests::Said,
    service::{names_successor, not_leader},
};

/// Another holder serves the address the lease named under term 4, and
/// leads term 5: the standby follows under the term the frames state, and
/// the successor named at the end is said under it.
#[tokio::test]
async fn a_stream_is_followed_under_the_term_its_frames_state_not_the_one_dialed() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    standing.send_replace(bed.holds("leader-1", 4));
    let leader = standby.shared.leader_elsewhere();
    let frame = proto::ReplicationBatch {
        acquired_at_micros: 33,
        acquired_by: format!("leader-2@{}", bed.addr),
        acquired_term: 5,
        ..proto::ReplicationBatch::default()
    };
    let left = Status::aborted("this replica no longer leads term 5");
    let end = names_successor(&left, "standby-0".to_owned());
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.says(frame).await;
        opened.refuses(end).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
    assert_eq!(ended.next, Next::Lease);
    assert_eq!(
        standby.shared.generations.synced_term(),
        5,
        "the frame's term"
    );
    assert_eq!(said.named(), vec![(true, 5)], "the successor, under term 5");
}

/// A leader that left for a named successor says the name at the end of a
/// stream that stood. The standby tells its election whether the name is
/// its own. An end with no detail says nothing, as the end a leader of an
/// earlier build sends, and neither does a detail that names nobody.
#[tokio::test]
async fn a_stream_that_ends_with_a_successors_name_says_it_to_the_election() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    standing.send_replace(bed.holds("leader-1", 7));
    let leader = standby.shared.leader_elsewhere();
    let words = "this replica no longer leads term 7";
    let left = Status::aborted(words);
    for (end, says) in [
        (
            names_successor(&left, "standby-0".to_owned()),
            vec![(true, 7)],
        ),
        (
            names_successor(&left, "standby-1".to_owned()),
            vec![(false, 7)],
        ),
        (left.clone(), Vec::new()),
        (not_leader(Code::Aborted, words, String::new()), Vec::new()),
    ] {
        let applied = AtomicBool::new(false);
        let script = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            opened.says(proto::ReplicationBatch::default()).await;
            opened.refuses(end).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
        assert_eq!(ended.next, Next::Lease);
        let why = format!("Aborted: {words}");
        assert_eq!(ended.why.as_deref(), Some(why.as_str()));
        // A frame of an older build: the term the stream was dialed at.
        assert_eq!(said.named(), says);
    }
    assert_eq!(standby.shared.generations.synced_term(), 7);
}

/// A stream that ends with a successor's name before its first frame
/// states no take: the name is passed on to nobody.
#[tokio::test]
async fn a_name_at_the_end_of_a_stream_before_its_first_frame_is_passed_on_to_nobody() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby) = standing_by(&bed, FIVE);
    let (door, said) = Said::door();
    standby.shared.told_through(door);
    standing.send_replace(bed.holds("leader-1", 7));
    let leader = standby.shared.leader_elsewhere();
    let left = Status::aborted("this replica no longer leads term 7");
    let end = names_successor(&left, "standby-0".to_owned());
    let applied = AtomicBool::new(false);
    let script = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened.refuses(end).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&leader, &applied), script);
    assert_eq!(ended.next, Next::Lease);
    assert_eq!(said.named(), Vec::new(), "no frame stated a take");
}
