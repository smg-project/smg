use super::*;
use crate::service::controller::service::nomination;

const FIVE_SECONDS: Duration = Duration::from_secs(5);

#[tokio::test(start_paused = true)]
async fn a_wait_for_a_synced_standby_is_met_by_a_standing_streams_own_word() {
    let leader = Leader::leading();
    leader.writes(3);
    let replication = leader.replication();
    let (term, wait, at_once) = (leader.term, Duration::from_millis(200), Duration::ZERO);
    let begun = tokio::time::Instant::now();
    assert!(replication.synced_standby(term, "", wait).await.is_err());
    assert_eq!(begun.elapsed(), wait);

    let mut feed = joined(&replication, STANDBY, leader.term, START, 0, leader.at);
    let head = leader.log.head();
    assert_eq!(batch(feed.look(leader.at)).head_seq, head.seq);
    assert_eq!(feed.place, head);
    assert!(replication.synced_standby(term, "", wait).await.is_err());
    feed.ack(head.seq);
    let begun = tokio::time::Instant::now();
    assert!(replication.synced_standby(term, "", wait).await.is_ok());
    assert_eq!(begun.elapsed(), Duration::ZERO);
    drop(feed);
    assert!(replication.synced_standby(term, "", wait).await.is_err());

    let feed = joined(&replication, STANDBY, leader.term, head, 0, leader.at);
    assert!(replication.synced_standby(term, "", at_once).await.is_ok());
    drop(feed);

    let lost = past_the_head(&leader);
    let mut feed = joined(&replication, STANDBY, leader.term, lost, 0, leader.at);
    assert_eq!(resync(&mut feed, leader.at), Why::Place(lost));
    let rows = batch(feed.look(leader.at));
    assert!(rows.snapshot.is_some_and(|part| part.last));
    assert_eq!((feed.place, feed.acked), (head, head.seq));
    assert!(replication.synced_standby(term, "", at_once).await.is_err());
    feed.ack(head.seq);
    assert!(replication.synced_standby(term, "", at_once).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_a_synced_standby_reads_the_head_once() {
    let leader = Leader::leading();
    leader.writes(3);
    let replication = leader.replication();
    let mut feed = joined(&replication, STANDBY, leader.term, START, 0, leader.at);
    let head = leader.log.head();
    assert_eq!(batch(feed.look(leader.at)).head_seq, head.seq);
    let mut waiting = JoinSet::new();
    waiting.spawn({
        let (replication, term, wait) = (replication.clone(), leader.term, FIVE_SECONDS);
        async move { replication.synced_standby(term, "", wait).await.is_ok() }
    });
    // The wait began and read the head: a write lands behind it.
    tokio::task::yield_now().await;
    Journal::generation(&*leader.log, None, 9);
    assert!(leader.log.head().seq > head.seq);
    feed.ack(head.seq);
    let met = waiting.join_next().await.expect("the wait's task");
    assert!(met.expect("the wait"));
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_a_synced_standby_is_over_at_once_where_no_standby_can_follow() {
    let leader = Leader::over(journaled_from(&LeasePlace::Process, 0));
    leader.store.set_term(leader.term);
    let begun = tokio::time::Instant::now();
    let (replication, term) = (leader.replication(), leader.term);
    assert!(replication
        .synced_standby(term, "", FIVE_SECONDS)
        .await
        .is_err());
    assert_eq!(begun.elapsed(), Duration::ZERO);
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_a_synced_standby_reads_no_stream_of_an_earlier_term() {
    let leader = Leader::leading();
    leader.writes(3);
    let replication = leader.replication();
    let mut feed = joined(&replication, STANDBY, leader.term, START, 0, leader.at);
    let old = leader.log.head();
    assert_eq!(batch(feed.look(leader.at)).head_seq, old.seq);
    feed.ack(old.seq);
    let at_once = Duration::ZERO;
    assert!(replication
        .synced_standby(leader.term, "", at_once)
        .await
        .is_ok());

    let restored = Position {
        seq: 2,
        term: leader.term + 1,
    };
    leader.log.restart(restored).expect("a later term's place");
    leader.store.set_term(leader.term + 2);
    let head = leader.log.head();
    assert_eq!(head.term, leader.term + 2);
    assert!(
        head.seq < old.seq,
        "{head:?} under the old stream's {old:?}"
    );
    assert!(replication
        .synced_standby(head.term, "", at_once)
        .await
        .is_err());
    drop(feed);
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_a_synced_standby_ends_unmet_where_the_lead_is_over() {
    let mut leader = Leader::leading();
    let replication = leader.replication();
    let begun = tokio::time::Instant::now();
    let mut waiting = JoinSet::new();
    waiting.spawn({
        let (replication, term, wait) = (replication.clone(), leader.term, FIVE_SECONDS);
        async move { replication.synced_standby(term, "", wait).await.is_ok() }
    });
    // The wait takes its first look and sleeps, so the lead ends under a sleeping wait.
    tokio::task::yield_now().await;
    let released = leader.elector.step_down(None, Instant::now());
    assert!(released.expect("the release"));
    let met = waiting.join_next().await.expect("the wait's task");
    assert!(!met.expect("the wait"));
    assert!(begun.elapsed() <= RECHECK, "{:?}", begun.elapsed());
}

fn leave_named(source: &Replication, term: u64, successor: &str) -> Option<oneshot::Sender<()>> {
    let mut said = None;
    source.names(term, successor.to_owned(), |left| said = Some(left));
    said
}

fn past_the_fence(leader: &Leader) -> Instant {
    leader.at + ElectionSettings::default().renew_deadline + Duration::from_millis(1)
}

#[tokio::test(start_paused = true)]
async fn a_wait_for_a_named_standby_is_met_by_that_standbys_word_alone() {
    let leader = Leader::leading();
    leader.writes(3);
    let replication = leader.replication();
    let (term, wait, at_once) = (leader.term, Duration::from_millis(200), Duration::ZERO);
    let head = leader.log.head();
    let other = joined(&replication, "controller-2", term, head, 0, leader.at);
    assert_eq!(replication.synced_standby(term, "", at_once).await, Ok(()));
    let begun = tokio::time::Instant::now();
    let unmet = replication.synced_standby(term, STANDBY, wait).await;
    assert_eq!(unmet, Err(Unsynced::NotJoined));
    assert_eq!(begun.elapsed(), wait);

    let mut feed = joined(&replication, STANDBY, term, START, 0, leader.at);
    assert_eq!(batch(feed.look(leader.at)).head_seq, head.seq);
    let unmet = replication.synced_standby(term, STANDBY, wait).await;
    assert_eq!(unmet, Err(Unsynced::Behind));
    feed.ack(head.seq);
    let met = replication.synced_standby(term, STANDBY, at_once).await;
    assert_eq!(met, Ok(()));
    drop(feed);
    let unmet = replication.synced_standby(term, STANDBY, at_once).await;
    assert_eq!(unmet, Err(Unsynced::NotJoined));
    drop(other);
}

#[test]
fn a_stream_of_a_named_leave_ends_behind_the_elections_answer_and_names_the_successor() {
    let leader = Leader::leading();
    leader.writes(1);
    let take = leader.elector.observed().expect("the take").take();
    let replication = leader.replication();
    let mut named = joined(&replication, STANDBY, leader.term, START, 0, leader.at);
    let mut other = joined(
        &replication,
        "controller-2",
        leader.term,
        START,
        0,
        leader.at,
    );
    let left = leave_named(&replication, leader.term, STANDBY).expect("the name's word is said");
    assert!(matches!(named.look(leader.at), Step::Batch(_)));
    let past = past_the_fence(&leader);
    assert!(end_of(&mut named, past).is_none());
    assert!(end_of(&mut other, past).is_none());
    left.send(())
        .expect("the cell holds the answer's other end");
    for feed in [&mut named, &mut other] {
        let status = end_of(feed, past).expect("the stream's end");
        assert_eq!(status.code(), Code::Aborted);
        assert_eq!(
            status.message(),
            format!("this replica no longer leads term {}", leader.term)
        );
        let left = Some((take.clone(), leader.term));
        assert_eq!(nomination(&status), Some((STANDBY.to_owned(), left)));
    }
}

#[test]
fn a_stream_ends_with_no_name_where_the_election_left_no_lease_at_the_word() {
    let leader = Leader::leading();
    let past = past_the_fence(&leader);
    let unnamed = |status: Status| {
        assert_eq!(status.code(), Code::Aborted);
        assert_eq!(successor(&status), None);
        assert!(status.details().is_empty());
    };
    let mut feed = leader.feed(START, RING);
    unnamed(end_of(&mut feed, past).expect("the stream's end"));

    let mut feed = leader.feed(START, RING);
    let left = leave_named(&feed.source, leader.term, STANDBY).expect("the name's word is said");
    assert!(end_of(&mut feed, past).is_none());
    drop(left);
    unnamed(end_of(&mut feed, past).expect("the stream's end"));

    let mut feed = leader.feed(START, RING);
    let later = leader.term + 1;
    let left = leave_named(&feed.source, later, STANDBY).expect("the name's word is said");
    left.send(())
        .expect("the cell holds the answer's other end");
    unnamed(end_of(&mut feed, past).expect("the stream's end"));

    let mut feed = leader.feed(START, RING);
    let first = leave_named(&feed.source, leader.term, STANDBY).expect("the name's word is said");
    let second = leave_named(&feed.source, leader.term, "controller-2");
    assert!(second.is_none(), "a second name's word was said");
    first
        .send(())
        .expect("the cell holds the first answer's other end");
    let status = end_of(&mut feed, past).expect("the stream's end");
    assert_eq!(successor(&status).as_deref(), Some(STANDBY));
}

#[test]
fn a_look_after_a_late_renewal_waits_for_the_failed_samples_retry() {
    let mut leader = Leader::leading();
    let mut feed = restores::unsampled_from(&leader, leader.log.head());
    let past = past_the_fence(&leader);
    let failed = past - BEAT / 2;
    feed.beat = failed;
    assert!(matches!(feed.look(failed), Step::Idle));
    let retry = failed + BEAT;
    assert_eq!(feed.next_look, retry);
    let _left = leave_named(&feed.source, leader.term, STANDBY).expect("the name's word is said");
    assert!(matches!(feed.look(past), Step::Idle));
    assert_eq!(feed.next_look, past + RECHECK);
    let renewed = past + RECHECK;
    let renewal = leader.elector.tick(renewed);
    assert!(
        matches!(renewal, Ok(TickOutcome::Renewed { .. })),
        "{renewal:?}"
    );
    assert!(matches!(feed.look(renewed), Step::Idle));
    assert_eq!(feed.next_look, retry, "not the recheck, which is spent");
}

#[test]
fn a_hand_off_behind_a_replaced_policy_waits_for_each_copy_that_replaces_it() {
    use super::rate_limits::{follows_from, policies, PLAIN, POLICY};
    use crate::service::controller::policy::generations::Format;

    let leader = Leader::leading();
    let documents = policies(&leader.store);
    let source = leader.replication().telling(Arc::clone(&documents));
    let mut feed = follows_from(&source, &leader, leader.log.head(), true);
    feed.backlog = 1;
    let apply = |policy: &str| {
        documents
            .apply(policy.into(), Format::Yaml)
            .expect("a policy");
        leader.log.head().seq
    };
    let send = |feed: &mut Feed| {
        let sent = batch(feed.look(leader.at));
        assert_eq!(sent.events.len(), 1);
        feed.ack(sent.first_seq);
        sent.first_seq
    };
    let limited = apply(POLICY);
    let removed = apply(PLAIN);
    assert_eq!(send(&mut feed), limited);
    let again = apply(POLICY);
    assert_eq!(send(&mut feed), removed);
    assert_eq!(send(&mut feed), again);
    let (first, second) = (again + 1, again + 2);
    assert_eq!(leader.log.head().seq, second, "a copy for each limit");
    assert_eq!(send(&mut feed), first);
    let said = |seq| source.standing.said(leader.term, STANDBY, seq);
    assert_eq!(
        said(limited),
        Some(false),
        "the second limit's copy is owed"
    );
    assert_eq!(send(&mut feed), second);
    assert_eq!(said(second), Some(true));
}
