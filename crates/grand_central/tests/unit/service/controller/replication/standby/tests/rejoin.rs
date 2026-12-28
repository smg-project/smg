use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::{
    lag::take,
    stream::{heartbeat, resync, standing_by_over, Bed, FIVE},
    *,
};
use crate::service::elector::{LeaseRecord, MemoryLease};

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
        // Without x-smg-take-verified (a real leader returns Unvouched for a missing writer), an
        // incremental continuation must be rejected so the standby asks for a snapshot.
        let next_entry = entries(&leader.1, after_term_1).remove(0);
        opened
            .says(stamped(batch(&next_entry), &holder, 99, 2))
            .await;
        if timeout(Duration::from_millis(500), opened.frame())
            .await
            .is_err()
        {
            opened.refuses(Status::unavailable("end")).await;
        }
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied_2), stream_2);
    assert_eq!(ended.next, Next::Join);
    assert!(!applied_2.load(Relaxed));
    assert_eq!(standby.follower.place_with_take(), (after_term_1, None));

    // Recover via snapshot, matching a real leader's Unvouched response for the missing writer.
    let head = leader.1.head();
    let snap = parts(Arc::new(leader.0.checkpoint()), lag.origin);
    let applied_3 = AtomicBool::new(false);
    let stream_3 = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("snapshot hello");
        };
        assert_eq!(hello.last_applied_term, 0);
        assert_eq!(hello.last_applied_acquired_at_micros, 0);
        assert!(hello.last_applied_acquired_by.is_empty());
        opened.says(stamped(resync(), &holder, 99, 2)).await;
        for part in &snap {
            opened.says(stamped(part.clone(), &holder, 99, 2)).await;
        }
        let ack = Frame::Ack(proto::ReplicationAck { seq: head.seq });
        assert_eq!(opened.frame().await, Some(ack));
        opened.refuses(Status::unavailable("caught-up")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named, &applied_3), stream_3);
    assert_eq!(ended.next, Next::Wait);
    assert_eq!(
        standby.follower.place_with_take(),
        (head, Some(take(&holder, 99)))
    );
}

#[tokio::test]
async fn a_first_batch_from_an_unverified_cross_term_leader_asks_for_a_snapshot_instead_of_certifying_diverged_rows(
) {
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
        assert!(lag.synced(now));
        let place = standby.follower.place();
        assert_eq!(row_keys(&standby.follower), vec!["http://alpha:8000"]);

        let leader_c = journaled_from(&LeasePlace::File("shared".into()), 0);
        leader_c.0.set_term(1);
        leader_c.0.upsert(facts("http://beta:8000", 1));
        assert_eq!(leader_c.1.head(), place);
        leader_c.0.set_term(2);
        let term_start = entries(&leader_c.1, place)
            .into_iter()
            .next()
            .expect("term 2 start");

        let holds_c = bed.holds("leader-c", 2);
        let holder_c = holds_c.holder.clone();
        standing.send_replace(holds_c);
        let named_c = standby.shared.leader_elsewhere();
        lag.tell(Some((&take(&holder_c, 33), 2)));

        // Simulate a pre-change leader in term 2 that omits x-smg-take-verified (Bed's default).
        let first_c = if with_event {
            stamped(batch(&term_start), &holder_c, 33, 2)
        } else {
            stamped(heartbeat(place), &holder_c, 33, 2)
        };
        let applied_c = AtomicBool::new(false);
        let stream_c = async {
            let mut opened = bed.opened().await;
            let Some(Frame::Hello(hello)) = opened.frame().await else {
                panic!("reconnect hello");
            };
            assert_eq!(hello.last_applied_seq, place.seq);
            assert_eq!(hello.last_applied_term, 1);
            assert_eq!(hello.last_applied_acquired_at_micros, 11);
            assert_eq!(hello.last_applied_acquired_by, holder_a);
            opened.says(first_c).await;
            if timeout(Duration::from_millis(500), opened.frame())
                .await
                .is_err()
            {
                opened.refuses(Status::unavailable("end")).await;
            }
        };
        let (ended, ()) = tokio::join!(standby.stream(&named_c, &applied_c), stream_c);
        assert_eq!(
            ended.next,
            Next::Join,
            "unverified cross-term leader must force snapshot (with_event={with_event})"
        );
        assert!(!applied_c.load(Relaxed));
        assert!(lag.unsynced_at(now));
        assert_eq!(
            standby.follower.place_with_take(),
            (place, Some(take(&holder_a, 11))),
            "diverged rows must not be certified under leader C's take"
        );
        assert_eq!(row_keys(&standby.follower), vec!["http://alpha:8000"]);

        let parts = parts(Arc::new(leader_c.0.checkpoint()), now);
        let head_c = leader_c.1.head();
        let applied_snap = AtomicBool::new(false);
        let stream_snap = async {
            let mut opened = bed.opened().await;
            let Some(Frame::Hello(hello)) = opened.frame().await else {
                panic!("snapshot hello");
            };
            assert_eq!(hello.last_applied_term, 0);
            assert_eq!(hello.last_applied_acquired_at_micros, 0);
            assert!(hello.last_applied_acquired_by.is_empty());
            opened.says(stamped(resync(), &holder_c, 33, 2)).await;
            for part in &parts {
                opened.says(stamped(part.clone(), &holder_c, 33, 2)).await;
            }
            let ack = Frame::Ack(proto::ReplicationAck { seq: head_c.seq });
            assert_eq!(opened.frame().await, Some(ack));
            opened.refuses(Status::unavailable("done")).await;
        };
        let (ended, ()) = tokio::join!(standby.stream(&named_c, &applied_snap), stream_snap);
        assert_eq!(ended.next, Next::Wait);
        assert!(lag.synced(now));
        assert_eq!(row_keys(&standby.follower), vec!["http://beta:8000"]);
        assert_eq!(
            standby.follower.place_with_take(),
            (head_c, Some(take(&holder_c, 33)))
        );
    }

    // Converse: a verified cross-term leader resumes incrementally without a snapshot.
    let mut bed = Bed::new().await;
    bed.confirm_verified();
    let (_elector, standing, standby, _own) = standing_by_over(&bed, FIVE);
    let lag = standby.lag.lag();
    let now = lag.origin;
    let leader = journaled_from(&LeasePlace::File("shared".into()), 0);
    leader.0.set_term(1);
    leader.0.upsert(facts("http://alpha:8000", 1));
    let holds_a = bed.holds("leader-a", 1);
    let holder_a = holds_a.holder.clone();
    standing.send_replace(holds_a);
    let named_a = standby.shared.leader_elsewhere();
    lag.tell(Some((&take(&holder_a, 11), 1)));
    let applied = AtomicBool::new(false);
    let stream_a = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        for entry in entries(&leader.1, start(&leader.1)) {
            opened.says(stamped(batch(&entry), &holder_a, 11, 1)).await;
            let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::unavailable("gone")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named_a, &applied), stream_a);
    assert_eq!(ended.next, Next::Wait);
    let place = standby.follower.place();

    leader.0.set_term(2);
    let term_start = entries(&leader.1, place)
        .into_iter()
        .next()
        .expect("term 2 start");
    let holds_c = bed.holds("leader-c", 2);
    let holder_c = holds_c.holder.clone();
    standing.send_replace(holds_c);
    let named_c = standby.shared.leader_elsewhere();
    lag.tell(Some((&take(&holder_c, 33), 2)));
    let applied_c = AtomicBool::new(false);
    let stream_c = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened
            .says(stamped(batch(&term_start), &holder_c, 33, 2))
            .await;
        let ack = Frame::Ack(proto::ReplicationAck {
            seq: term_start.at.seq,
        });
        assert_eq!(opened.frame().await, Some(ack));
        opened.refuses(Status::unavailable("done")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named_c, &applied_c), stream_c);
    assert_eq!(ended.next, Next::Wait);
    assert!(applied_c.load(Relaxed));
    assert!(lag.synced(now));
    assert_eq!(
        standby.follower.place_with_take(),
        (term_start.at, Some(take(&holder_c, 33)))
    );
}

type Deposable = (
    Elector,
    watch::Sender<ElectionObservation>,
    Standby,
    Replica,
    LeaseRecord,
);

/// `wrote` runs ahead of the election: the lease it takes opens a renew deadline later.
fn deposable(
    bed: &Bed,
    lease: MemoryLease,
    wrote: impl FnOnce(&MemoryStore, &Objects<Members>),
) -> Deposable {
    use crate::service::controller::{replication::election, Controller};

    let mut elector = Elector::new(
        Box::new(lease),
        "leader-a@127.0.0.1:1",
        ElectionSettings::default(),
    )
    .expect("valid settings");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let place = LeasePlace::File("shared".into());
    let journal = journaled_from(&place, 0);
    let own = (Arc::clone(&journal.0), Arc::clone(&journal.1));
    let catalog = Controller::served_catalog(registry::StageRegistry::builtin());
    let (side, writer) = written(stood);
    let journal = followed(journal);
    wrote(&journal.0, &journal.3);
    let shared = Shared::new(
        "leader-a".to_owned(),
        "127.0.0.1:1".to_owned(),
        &elector,
        side,
        journal,
        (Arc::new(catalog), &place),
        1,
    )
    .expect("deciders start");
    let mut standby = Standby::new(Arc::new(shared), bed.addr.port(), None, writer);
    standby.quiet = FIVE;

    let now = standby.lag.lag().origin;
    let Ok(TickOutcome::Acquired { term }) =
        elector.tick_with_readiness(now, true, |term, take, synced| {
            let started = election::taken(&own.0, term, synced);
            if started {
                own.1.note_take(term, None, false, take.clone());
            }
            started
        })
    else {
        panic!("leader-a acquires term 1");
    };
    assert_eq!(term, 1);
    let mine = elector.observed().expect("held record").clone();
    (elector, standing, standby, own, mine)
}

fn depose(
    elector: &mut Elector,
    lease: &mut MemoryLease,
    mine: &LeaseRecord,
    bed: &Bed,
    standing: &watch::Sender<ElectionObservation>,
    standby: &Standby,
) -> (Leader, String, Take) {
    use crate::service::elector::{ConditionalWriteOutcome, LeaseBackend};

    let now = standby.lag.lag().origin;
    let holds_b = bed.holds("leader-b", 1);
    let holder_b = holds_b.holder.clone();
    let replacement = LeaseRecord {
        holder: holder_b.clone(),
        term: 1,
        acquired_at_micros: mine.acquired_at_micros + 1,
        renewed_at_micros: mine.renewed_at_micros + 1,
        duration_ms: mine.duration_ms,
        released_by: None,
    };
    assert_eq!(
        lease.write(Some(mine), &replacement).expect("write"),
        ConditionalWriteOutcome::Done
    );
    assert!(matches!(
        elector.tick(now + Duration::from_millis(10)),
        Ok(TickOutcome::Lost { term: 1, .. })
    ));
    standing.send_replace(holds_b);
    let take_b = take(&holder_b, replacement.acquired_at_micros);
    standby.lag.lag().tell(Some((&take_b, 1)));
    let named_b = standby.shared.leader_elsewhere();
    (named_b, holder_b, take_b)
}

#[tokio::test]
async fn a_deposed_leader_retires_its_closed_lead_to_restore_a_reused_term_snapshot_while_an_active_leader_refuses_it(
) {
    let mut bed = Bed::new().await;
    let mut lease = MemoryLease::new();
    let (mut elector, standing, standby, (_store_a, log_a), mine) =
        deposable(&bed, lease.clone(), |store, objects| {
            store.set_term(1);
            let alpha = facts("http://alpha:8000", 1);
            let laid = objects.upsert(store, alpha, crate::store::Registrant::Control);
            assert!(laid.is_some());
        });
    let now = standby.lag.lag().origin;
    let head = log_a.head();

    let leader_b = journaled_from(&LeasePlace::File("shared".into()), 0);
    leader_b.0.set_term(1);
    leader_b.0.upsert(facts("http://beta:8000", 1));
    assert_eq!(leader_b.1.head(), head);
    let parts = snapshot(&(Arc::clone(&leader_b.0), Arc::clone(&leader_b.1)), now);

    // Active un-fenced leader must still refuse a snapshot at its own led term.
    let mut staged = standby.follower.staging();
    let (cut, told, spending) = staged
        .take(&parts[0], now)
        .expect("part")
        .expect("whole cut");
    assert_eq!(
        standby.follower.restore(cut, told.as_ref(), spending),
        Ok(false),
        "active leader must not be overwritten by same-term snapshot"
    );
    assert_eq!(row_keys(&standby.follower), vec!["http://alpha:8000"]);
    assert!(log_a.leads(1).is_ok());

    // Now depose leader-a: leader-b takes the lease reusing term 1, closing leader-a's fence.
    let (named_b, holder_b, take_b) =
        depose(&mut elector, &mut lease, &mine, &bed, &standing, &standby);
    assert!(
        log_a.leads(1).is_ok(),
        "losing the lease closes the fence while leaving log leading until restore"
    );

    let lag = standby.lag.lag();
    let applied = AtomicBool::new(false);
    let stream_b = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("hello");
        };
        assert_eq!(
            (hello.last_applied_seq, hello.last_applied_term),
            (head.seq, 1)
        );
        assert_eq!(
            hello.last_applied_acquired_at_micros,
            mine.acquired_at_micros
        );
        assert_eq!(hello.last_applied_acquired_by, mine.holder);
        opened
            .says(stamped(resync(), &holder_b, take_b.stamp, 1))
            .await;
        for part in &parts {
            opened
                .says(stamped(part.clone(), &holder_b, take_b.stamp, 1))
                .await;
        }
        let ack = Frame::Ack(proto::ReplicationAck { seq: head.seq });
        assert_eq!(opened.frame().await, Some(ack));
        opened.refuses(Status::unavailable("done")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named_b, &applied), stream_b);
    assert_eq!(
        ended.next,
        Next::Wait,
        "deposed leader must restore same-term snapshot instead of looping: {:?}",
        ended.why
    );
    assert!(applied.load(Relaxed));
    assert_eq!(row_keys(&standby.follower), vec!["http://beta:8000"]);
    assert_eq!(standby.follower.place_with_take(), (head, Some(take_b)));
    assert!(log_a.leads(1).is_err());
    assert!(lag.synced(now));
}

#[tokio::test]
async fn a_deposed_leader_with_rate_limit_copies_restores_a_reused_term_snapshot_once_old_leases_drain(
) {
    use crate::{
        service::controller::{
            gateways::tests::lease,
            policy::generations::Format,
            replication::tests::{rate_limit_passes, rate_limit_policy, reused_term_snapshot},
        },
        store::{GatewayId, LookOutcome},
    };

    let mut bed = Bed::new().await;
    bed.confirm_copies();
    let mut lease_store = MemoryLease::new();
    let (mut elector, standing, standby, (store_a, _log_a), mine) =
        deposable(&bed, lease_store.clone(), |_, _| {});
    let now = standby.lag.lag().origin;
    let policy = rate_limit_policy();
    standby
        .shared
        .generations
        .apply_under(
            standby.shared.generations.lead(),
            policy.into(),
            Format::Yaml,
        )
        .expect("leader-a applies rate-limit policy");

    let (parts, cut_b) = reused_term_snapshot(true, &[policy], Some((17, 10)));
    assert_eq!(cut_b.term, 1);

    // Depose leader-a while leader-b reuses term 1, and hold an active old-term lease on file.
    let (named_b, holder_b, take_b) = depose(
        &mut elector,
        &mut lease_store,
        &mine,
        &bed,
        &standing,
        &standby,
    );
    let mut record = lease(GatewayId(1), 1, now);
    record.term = 1;
    store_a.issue_decided(record, |_| ()).expect("old lease");
    let mut busy = store_a.at_work();
    assert_eq!(busy.look(), LookOutcome::Quiet);
    let lag = standby.lag.lag();

    // While an old-term lease is still on file, the snapshot must not be acknowledged.
    let applied_busy = AtomicBool::new(false);
    let parts_busy = parts.clone();
    let holder_b_busy = holder_b.clone();
    let stream_busy = async move {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened
            .says(stamped(resync(), &holder_b_busy, take_b.stamp, 1))
            .await;
        for part in &parts_busy {
            opened
                .says(stamped(part.clone(), &holder_b_busy, take_b.stamp, 1))
                .await;
        }
        assert_eq!(
            opened.frame().await,
            None,
            "snapshot must not ack while old leases remain on file"
        );
        bed
    };
    let (ended_busy, mut bed) = tokio::join!(standby.stream(&named_b, &applied_busy), stream_busy);
    assert_eq!(ended_busy.next, Next::Join);
    assert!(store_a.longest_on_file(0, None).1);

    // Once the old decider finishes and drains the old lease, the same-term snapshot finishes.
    busy.apply();
    drop(busy);
    assert!(!store_a.longest_on_file(0, None).1);

    let applied_ok = AtomicBool::new(false);
    let stream_ok = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("snapshot retry hello");
        };
        assert_eq!(hello.last_applied_term, 0);
        opened
            .says(stamped(resync(), &holder_b, take_b.stamp, 1))
            .await;
        for part in &parts {
            opened
                .says(stamped(part.clone(), &holder_b, take_b.stamp, 1))
                .await;
        }
        let ack = Frame::Ack(proto::ReplicationAck { seq: cut_b.seq });
        assert_eq!(
            opened.frame().await,
            Some(ack),
            "deposed leader must finish same-term rate-limit snapshot once old leases drain"
        );
        opened.refuses(Status::unavailable("done")).await;
    };
    let (ended_ok, ()) = tokio::join!(standby.stream(&named_b, &applied_ok), stream_ok);
    assert_eq!(
        ended_ok.next,
        Next::Wait,
        "deposed leader must not loop after old leases drain: {:?}",
        ended_ok.why
    );
    assert!(applied_ok.load(Relaxed));
    assert!(lag.synced(now));
    assert_eq!(standby.follower.place_with_take(), (cut_b, Some(take_b)));
    assert!(
        !rate_limit_passes(&store_a, 17, 0, Instant::now()),
        "replacement leader's tenant rate-limit spending must be installed"
    );
}

#[tokio::test]
async fn a_deposed_leader_reports_spec_file_drift_after_a_same_term_replacement_supplies_a_newer_policy(
) {
    use crate::{
        document::operator::test_support::{LEAST_LOAD, RANDOM},
        service::controller::{
            policy::generations::Format, replication::tests::reused_term_snapshot,
        },
    };

    let mut bed = Bed::new().await;
    bed.confirm_copies();
    let mut lease_store = MemoryLease::new();
    let (mut elector, standing, standby, _own, mine) =
        deposable(&bed, lease_store.clone(), |_, _| {});
    let now = standby.lag.lag().origin;
    standby
        .shared
        .generations
        .shown(Some(LEAST_LOAD.as_bytes()), Format::Yaml);

    let (parts, cut_b) = reused_term_snapshot(true, &[LEAST_LOAD, RANDOM], None);
    assert_eq!(cut_b.term, 1);

    let (named_b, holder_b, take_b) = depose(
        &mut elector,
        &mut lease_store,
        &mine,
        &bed,
        &standing,
        &standby,
    );
    let lag = standby.lag.lag();
    let applied = AtomicBool::new(false);
    let stream_b = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened
            .says(stamped(resync(), &holder_b, take_b.stamp, 1))
            .await;
        for part in &parts {
            opened
                .says(stamped(part.clone(), &holder_b, take_b.stamp, 1))
                .await;
        }
        let ack = Frame::Ack(proto::ReplicationAck { seq: cut_b.seq });
        assert_eq!(opened.frame().await, Some(ack));
        opened.refuses(Status::unavailable("done")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named_b, &applied), stream_b);
    assert_eq!(ended.next, Next::Wait);
    assert!(lag.synced(now));
    assert_eq!(standby.shared.generations.standing().0, 2);
    assert!(
        standby.shared.generations.file_differs(true),
        "synced former leader must report spec file drift after same-term replacement supplies newer policy"
    );
}

#[tokio::test]
async fn a_same_writer_backlog_resync_preserves_behind_and_holds_while_another_take_marks_reused() {
    // Part 1: same-writer forward resync (e.g. Why::Backlog) under term 1 keeps `behind` and
    // `holds` working for term-1 cursors, including across promotion to term 2.
    let mut bed = Bed::new().await;
    let (_elector, standing, standby, own) = standing_by_over(&bed, FIVE);
    let lag = standby.lag.lag();
    let now = lag.origin;
    let leader_a = journaled_from(&LeasePlace::File("shared".into()), 0);
    leader_a.0.set_term(1);
    leader_a.0.upsert(facts("http://alpha:8000", 1));
    let alpha_id = leader_a.0.checkpoint().rows[0].id;
    let holds_a = bed.holds("leader-a", 1);
    let holder_a = holds_a.holder.clone();
    standing.send_replace(holds_a);
    let named_a = standby.shared.leader_elsewhere();
    lag.tell(Some((&take(&holder_a, 11), 1)));

    let at_head = |mut frame: proto::ReplicationBatch, head: u64| {
        frame.head_seq = head;
        frame
    };
    let first_entries = entries(&leader_a.1, start(&leader_a.1));
    // Leader A advances to cut_3 (alpha still present); cut_3_at is leader A's head when sent.
    leader_a.0.upsert(facts("http://beta:8000", 1));
    let cut_3 = Arc::new(leader_a.0.checkpoint());
    let cut_3_at = cut_3.at;
    let cut_3_parts = parts(cut_3, now);

    let applied = AtomicBool::new(false);
    let stream_a = async {
        let mut opened = bed.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        for entry in &first_entries {
            opened.says(stamped(batch(entry), &holder_a, 11, 1)).await;
            let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        // Routine same-writer backlog resync at cut_3_at under the same term and take.
        opened
            .says(at_head(stamped(resync(), &holder_a, 11, 1), cut_3_at.seq))
            .await;
        for part in &cut_3_parts {
            opened
                .says(at_head(
                    stamped(part.clone(), &holder_a, 11, 1),
                    cut_3_at.seq,
                ))
                .await;
        }
        let ack = Frame::Ack(proto::ReplicationAck { seq: cut_3_at.seq });
        assert_eq!(opened.frame().await, Some(ack));
        opened.refuses(Status::unavailable("paused")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named_a, &applied), stream_a);
    assert_eq!(ended.next, Next::Wait);
    assert!(lag.synced(now));
    assert_eq!(
        standby.follower.place_with_take(),
        (cut_3_at, Some(take(&holder_a, 11)))
    );

    // After the snapshot is sent, leader A removes alpha at seq 4 and adds gamma at seq 5.
    assert!(leader_a.0.remove(alpha_id, 1).is_some());
    let removed_at = leader_a.1.head();
    assert_eq!((removed_at.seq, removed_at.term), (cut_3_at.seq + 1, 1));
    leader_a.0.upsert(facts("http://gamma:8000", 1));
    let gamma_at = leader_a.1.head();
    let tail_after_cut = entries(&leader_a.1, cut_3_at);
    assert!(
        standby.follower.log.behind(removed_at),
        "same-writer forward resync must keep behind true so a (T, n+1) watcher waits instead of reviving a removed worker"
    );
    assert!(
        standby.follower.log.holds(cut_3_at),
        "same-writer forward resync must keep holds true for the restored floor"
    );

    // Apply post-restore writes under term 1, then promote to term 2: retained term-1 cursors
    // remain valid in `holds` across promotion.
    let applied_tail = AtomicBool::new(false);
    let stream_tail = async {
        let mut opened = bed.opened().await;
        let Some(Frame::Hello(hello)) = opened.frame().await else {
            panic!("resume hello");
        };
        assert_eq!(hello.last_applied_seq, cut_3_at.seq);
        assert_eq!(hello.last_applied_term, 1);
        assert_eq!(hello.last_applied_acquired_at_micros, 11);
        assert_eq!(hello.last_applied_acquired_by, holder_a);
        for entry in &tail_after_cut {
            opened
                .says(at_head(
                    stamped(batch(entry), &holder_a, 11, 1),
                    gamma_at.seq,
                ))
                .await;
            let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::unavailable("done")).await;
    };
    let (ended, ()) = tokio::join!(standby.stream(&named_a, &applied_tail), stream_tail);
    assert_eq!(ended.next, Next::Wait);
    assert!(lag.synced(now));
    assert!(standby.follower.log.holds(removed_at));
    assert!(standby.follower.log.holds(gamma_at));

    own.0.set_term(2);
    assert!(
        standby.follower.log.holds(removed_at) && standby.follower.log.holds(gamma_at),
        "retained term-1 cursors after same-writer resync must remain valid in holds after promotion to term 2"
    );

    // Part 2: different-take forward restore under term 1 marks term 1 reused, and a subsequent
    // same-writer forward resync from the replacement take preserves that reused mark.
    let mut bed_b = Bed::new().await;
    let (_elector_b, standing_b, standby_b, _own_b) = standing_by_over(&bed_b, FIVE);
    let lag_b = standby_b.lag.lag();
    let now_b = lag_b.origin;
    let holds_a2 = bed_b.holds("leader-a", 1);
    let holder_a2 = holds_a2.holder.clone();
    standing_b.send_replace(holds_a2);
    let named_a2 = standby_b.shared.leader_elsewhere();
    lag_b.tell(Some((&take(&holder_a2, 11), 1)));
    let applied_a2 = AtomicBool::new(false);
    let stream_a2 = async {
        let mut opened = bed_b.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        for entry in &first_entries {
            opened.says(stamped(batch(entry), &holder_a2, 11, 1)).await;
            let ack = Frame::Ack(proto::ReplicationAck { seq: entry.at.seq });
            assert_eq!(opened.frame().await, Some(ack));
        }
        opened.refuses(Status::unavailable("gone")).await;
    };
    let (ended, ()) = tokio::join!(standby_b.stream(&named_a2, &applied_a2), stream_a2);
    assert_eq!(ended.next, Next::Wait);

    let leader_b = journaled_from(&LeasePlace::File("shared".into()), 0);
    leader_b.0.set_term(1);
    leader_b.0.upsert(facts("http://other-1:8000", 1));
    leader_b.0.upsert(facts("http://other-2:8000", 1));
    let b_cut_1 = Arc::new(leader_b.0.checkpoint());
    let b_cut_1_at = b_cut_1.at;
    let b_parts_1 = parts(b_cut_1, now_b);
    leader_b.0.upsert(facts("http://other-3:8000", 1));
    let b_cut_2 = Arc::new(leader_b.0.checkpoint());
    let b_cut_2_at = b_cut_2.at;
    let b_parts_2 = parts(b_cut_2, now_b);

    let holds_b = bed_b.holds("leader-b", 1);
    let holder_b = holds_b.holder.clone();
    standing_b.send_replace(holds_b);
    let named_b = standby_b.shared.leader_elsewhere();
    lag_b.tell(Some((&take(&holder_b, 22), 1)));
    let applied_b = AtomicBool::new(false);
    let stream_b = async {
        let mut opened = bed_b.opened().await;
        assert!(matches!(opened.frame().await, Some(Frame::Hello(_))));
        opened
            .says(at_head(stamped(resync(), &holder_b, 22, 1), b_cut_1_at.seq))
            .await;
        for part in &b_parts_1 {
            opened
                .says(at_head(
                    stamped(part.clone(), &holder_b, 22, 1),
                    b_cut_1_at.seq,
                ))
                .await;
        }
        let ack = Frame::Ack(proto::ReplicationAck {
            seq: b_cut_1_at.seq,
        });
        assert_eq!(opened.frame().await, Some(ack));
        // Second forward resync from the same replacement take B must NOT clear reused.
        opened
            .says(at_head(stamped(resync(), &holder_b, 22, 1), b_cut_2_at.seq))
            .await;
        for part in &b_parts_2 {
            opened
                .says(at_head(
                    stamped(part.clone(), &holder_b, 22, 1),
                    b_cut_2_at.seq,
                ))
                .await;
        }
        let ack = Frame::Ack(proto::ReplicationAck {
            seq: b_cut_2_at.seq,
        });
        assert_eq!(opened.frame().await, Some(ack));
        opened.refuses(Status::unavailable("done")).await;
    };
    let (ended, ()) = tokio::join!(standby_b.stream(&named_b, &applied_b), stream_b);
    assert_eq!(ended.next, Next::Wait);
    assert!(
        !standby_b.follower.log.holds(b_cut_2_at),
        "different-take restore must mark term 1 reused and keep that mark across later same-writer resyncs"
    );
    assert!(
        !standby_b.follower.log.behind(Position {
            seq: b_cut_2_at.seq + 1,
            term: 1,
        }),
        "different-take restore must exclude term 1 from behind even after a later same-writer resync"
    );
}
