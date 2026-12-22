use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{
    lag::take,
    stream::{heartbeat, resync, standing_by_over, Bed, FIVE},
    *,
};

fn stamped(
    mut batch: proto::ReplicationBatch,
    holder: &str,
    stamp: u64,
    term: u64,
) -> proto::ReplicationBatch {
    batch.acquired_by = holder.to_owned();
    batch.acquired_at_micros = stamp;
    batch.acquired_term = term;
    batch
}

fn row_keys(follower: &Follower) -> Vec<String> {
    follower
        .objects
        .checkpoint(&follower.store)
        .rows
        .into_iter()
        .map(|row| row.facts.key)
        .collect()
}

#[tokio::test]
async fn a_first_batch_of_another_take_under_the_same_term_forgets_sync_and_asks_for_a_snapshot() {
    for with_event in [false, true] {
        let mut bed = Bed::new().await;
        let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
        let lag = standby.lag.lag();
        let now = lag.origin;
        let leader_a = journaled_from(&LeasePlace::File("shared".into()), 0);
        leader_a.0.set_term(1);
        leader_a.0.upsert(facts("http://alpha:8000", 1));
        let holds_a = bed.holds("leader-a", 1);
        let holder_a = holds_a.holder.clone();
        standing.send_replace(holds_a);
        let named_a = standby.shared.leader_elsewhere();
        lag.tell(Some((&take(&holder_a, 11), 1)));

        let applied = AtomicBool::new(false);
        let stream_a = async {
            let mut opened = bed.opened().await;
            assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
            for entry in entries(&leader_a.1, start(&leader_a.1)) {
                opened.says(stamped(batch(&entry), &holder_a, 11, 1)).await;
                let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
                assert_eq!(opened.frame().await, Some(ack));
            }
            opened.refuses(Status::unavailable("gone")).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named_a, &applied), stream_a);
        assert_eq!(ended.next, Next::Wait);
        assert!(lag.synced(now), "synced under leader A");
        let place = standby.follower.place();
        assert_eq!(row_keys(&standby.follower), vec!["http://alpha:8000"]);

        let holds_b = bed.holds("leader-b", 1);
        let holder_b = holds_b.holder.clone();
        standing.send_replace(holds_b);
        let named_b = standby.shared.leader_elsewhere();
        lag.tell(Some((&take(&holder_b, 22), 1)));

        let leader_b = journaled_from(&LeasePlace::File("shared".into()), 0);
        leader_b.0.set_term(1);
        leader_b.0.upsert(facts("http://beta:8000", 1));
        leader_b.0.upsert(facts("http://gamma:8000", 1));
        let next_entry = entries(&leader_b.1, place)
            .into_iter()
            .find(|e| e.at.seq == place.seq + 1)
            .expect("an event past place");
        let first_b = if with_event {
            stamped(batch(&next_entry), &holder_b, 22, 1)
        } else {
            stamped(heartbeat(place), &holder_b, 22, 1)
        };

        let applied_b = AtomicBool::new(false);
        let stream_b = async {
            let mut opened = bed.opened().await;
            let Some(Frame::Hello(hello)) = opened.frame().await else {
                panic!("hello on reconnect");
            };
            assert_eq!(hello.last_applied_seq, place.seq);
            assert_eq!(hello.last_applied_term, place.term);
            assert_eq!(hello.last_applied_acquired_at_micros, 11);
            assert_eq!(hello.last_applied_acquired_by, holder_a);
            opened.says(first_b).await;
            if timeout(Duration::from_millis(500), opened.frame())
                .await
                .is_err()
            {
                opened.refuses(Status::unavailable("end")).await;
            }
        };
        let (ended, ()) = tokio::join!(standby.stream(&named_b, &applied_b), stream_b);
        assert_eq!(
            ended.next,
            Next::Join,
            "standby must ask for snapshot (with_event={with_event})"
        );
        assert!(!applied_b.load(Relaxed));
        assert_eq!(lag.asks(), 1);
        assert!(lag.unsynced_at(now));
        assert_eq!(standby.follower.place(), place);
        assert_eq!(row_keys(&standby.follower), vec!["http://alpha:8000"]);

        let parts = snapshot(&(Arc::clone(&leader_b.0), Arc::clone(&leader_b.1)), now);
        let head_b = leader_b.1.head();
        let applied_c = AtomicBool::new(false);
        let stream_c = async {
            let mut opened = bed.opened().await;
            let Some(Frame::Hello(hello)) = opened.frame().await else {
                panic!("snapshot request hello");
            };
            assert_eq!(hello.last_applied_term, 0);
            assert_eq!(hello.last_applied_acquired_at_micros, 0);
            assert!(hello.last_applied_acquired_by.is_empty());
            opened.says(stamped(resync(), &holder_b, 22, 1)).await;
            for part in &parts {
                opened.says(stamped(part.clone(), &holder_b, 22, 1)).await;
            }
            let ack = Frame::Ack(proto::ReplicationAck { seq: head_b.seq });
            assert_eq!(opened.frame().await, Some(ack));
            opened.refuses(Status::unavailable("done")).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named_b, &applied_c), stream_c);
        assert_eq!(ended.next, Next::Wait);
        assert!(lag.synced(now));
        assert_eq!(
            row_keys(&standby.follower),
            vec!["http://beta:8000", "http://gamma:8000"]
        );
        assert_eq!(
            standby.follower.place_with_take(),
            (head_b, Some(take(&holder_b, 22)))
        );
    }
}

#[tokio::test]
async fn a_standby_omits_take_after_an_earlier_term_batch_and_sends_it_once_caught_up() {
    let mut bed = Bed::new().await;
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
    let lag = standby.lag.lag();
    let leader = journaled_from(&LeasePlace::File("shared".into()), 0);
    leader.0.set_term(1);
    leader.0.upsert(facts("http://a:8000", 1));
    let after_term_1 = leader.1.head();
    leader.0.set_term(2);
    leader.0.upsert(facts("http://b:8000", 1));

    let holds = bed.holds("leader-2", 2);
    let holder = holds.holder.clone();
    standing.send_replace(holds);
    let named = standby.shared.leader_elsewhere();
    lag.tell(Some((&take(&holder, 99), 2)));

    let applied = AtomicBool::new(false);
    let stream_1 = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        for entry in entries(&leader.1, start(&leader.1))
            .into_iter()
            .filter(|e| e.at.term == 1)
        {
            opened.says(stamped(batch(&entry), &holder, 99, 2)).await;
            let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::unavailable("mid-catchup")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied), stream_1);
    assert_eq!(ended.next, Next::Wait);
    assert_eq!(standby.follower.place_with_take(), (after_term_1, None));

    let applied_2 = AtomicBool::new(false);
    let stream_2 = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("reconnect hello");
        };
        assert_eq!(hello.last_applied_seq, after_term_1.seq);
        assert_eq!(hello.last_applied_term, 1);
        assert_eq!(hello.last_applied_acquired_at_micros, 0);
        assert!(hello.last_applied_acquired_by.is_empty());
        for entry in entries(&leader.1, after_term_1) {
            opened.says(stamped(batch(&entry), &holder, 99, 2)).await;
            let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::unavailable("caught-up")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied_2), stream_2);
    assert_eq!(ended.next, Next::Wait);
    assert_eq!(
        standby.follower.place_with_take(),
        (leader.1.head(), Some(take(&holder, 99)))
    );
}
