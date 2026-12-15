//! After leaving a private lease, the replica drains queued words before trying to retake it.
//! On a shared lease it keeps its scheduled step so a standby can take the release.
//! A delayed fence opening can precede the step that logs leadership.

use super::*;

/// Queuing both words before startup rules out a scheduling race between leave and retake.
#[test]
fn a_term_said_behind_a_words_leave_is_counted_ahead_of_the_take() {
    let name = "a@127.0.0.1:1";
    let store = Arc::new(MemoryStore::new());
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let ahead = vec![Word::StepDown(None), Word::StepDown(Some(7))];
    let looping = looping_behind(elector, Arc::clone(&store), standing, ahead);
    until("the take above the term said", || {
        let stands = stood.borrow();
        stands.holder == name && stands.term == 8
    });
    assert_eq!(store.term(), 8);
    until("the line of the second lead", || {
        looping.count(": leading") == 2
    });
    let (left, text) = looping.stopped_with("stepped down");
    assert_eq!(left, 1, "{text}");
    assert_eq!(text.matches(": leading").count(), 2, "{text}");
}

/// The log forces a leave at term 1. The queued floor of 7 must rule out a retake at 6.
#[test]
fn a_term_said_behind_the_logs_leave_is_counted_ahead_of_the_take() {
    let name = "a@127.0.0.1:1";
    let store = followed(5);
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let ahead = vec![Word::StepDown(Some(7))];
    let looping = looping_behind(elector, Arc::clone(&store), standing, ahead);
    until("the take above the term said", || {
        let stands = stood.borrow();
        stands.holder == name && stands.term == 8
    });
    assert_eq!(store.term(), 8);
    until("the line of the lead", || looping.said(": leading"));
    let (said, text) = looping.stopped_with(RETAKES);
    assert_eq!(said, 1, "{text}");
    assert_eq!(left_under(&text), [Some(5)], "{text}");
    assert_eq!(lines_with(&text, ": leading"), 1, "{text}");
}

#[test]
fn a_leader_told_a_term_above_its_own_leaves_and_the_standby_leads_above_that_term() {
    let lease = MemoryLease::new();
    let candidate = |identity: &str| {
        Elector::new(Box::new(lease.clone()), identity, brisk()).expect("the settings are in order")
    };
    let (first, second) = (candidate("a@127.0.0.1:1"), candidate("b@127.0.0.1:2"));
    let (first_fence, second_fence) = (first.fence(), second.fence());
    let fences = [&*first_fence, &*second_fence];
    let second_store = Arc::new(MemoryStore::new());
    let (first_standing, first_stood) = watch::channel(ElectionObservation::default());
    let (second_standing, second_stood) = watch::channel(ElectionObservation::default());
    let first_running =
        start(first, Arc::new(MemoryStore::new()), first_standing).expect("a thread");
    wait_for("the first lead", fences, || {
        first_fence.leader_term(Instant::now()) == Some(1)
    });
    let second_running =
        start(second, Arc::clone(&second_store), second_standing).expect("a thread");
    wait_for("the second's first look", fences, || {
        second_stood.borrow().holder == "a@127.0.0.1:1"
    });

    // Only the leader receives the simulated gateway report. Its release carries the floor
    // to the standby. Each wait checks both fences for overlapping leadership.
    first_running
        .door()
        .saw(7)
        .expect("a term that leaves one to take");
    wait_for("the standby's take above the term said", fences, || {
        second_fence.leader_term(Instant::now()) == Some(8) && second_store.term() == 8
    });
    wait_for("the replica that left follows the taker", fences, || {
        *first_stood.borrow()
            == ElectionObservation {
                holder: "b@127.0.0.1:2".to_owned(),
                term: 8,
                looked: true,
                takeovers: [0; 2],
            }
    });
    assert_eq!(first_fence.leader_term(Instant::now()), None);
    first_running.stop();
    ended(first_running);
    second_running.stop();
    ended(second_running);
}

#[test]
fn a_replica_alone_over_its_own_lease_that_is_told_to_leave_leads_again_at_the_word() {
    // No other candidate can take this private lease. The minute-long period rules out
    // a scheduled step as the cause of the retake.
    let elector = Elector::alone("a@127.0.0.1:1", unhurried()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    looping
        .stop
        .send(Word::StepDown(Some(7)))
        .expect("the loop runs");
    until("the retake above the term said", || {
        fence.leader_term(Instant::now()) == Some(8)
    });
    until("the standing after the retake", || {
        stood.borrow().holder == "a@127.0.0.1:1"
    });
    assert_eq!(stood.borrow().term, 8);
    let (said, text) = looping.stopped_with(RETAKES);
    assert_eq!(said, 1, "{text}");
    assert_eq!(text.matches(": leading").count(), 2, "{text}");
    assert!(!text.contains("waits its turn"), "{text}");
    assert!(
        !text.contains("takes nothing for one lease duration"),
        "{text}"
    );
}

/// An extra step would log a wait or a missing holder. The scheduled step is a minute away.
#[test]
fn a_replica_another_can_follow_takes_no_step_at_the_word_to_leave() {
    let elector = Elector::new(Box::new(MemoryLease::new()), "a@127.0.0.1:1", unhurried())
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first take", || {
        stood.borrow().holder == "a@127.0.0.1:1"
    });
    looping
        .stop
        .send(Word::StepDown(None))
        .expect("the loop runs");
    until("the leave", || {
        looping.said("takes nothing for one lease duration")
    });
    // Allow time for an immediate step to log. Stopping produces neither line.
    thread::sleep(Duration::from_millis(200));
    let (_, text) = looping.stopped_with("stepped down");
    assert!(!text.contains("waits its turn"), "{text}");
    assert!(!text.contains("names no holder"), "{text}");
}

#[test]
fn a_leader_told_its_own_term_keeps_on_and_logs_no_second_line_of_leading() {
    // Reporting the held term must preserve the flag that suppresses repeat leadership logs.
    let elector = Elector::alone("a@127.0.0.1:1", brisk()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    until("the line of leading", || looping.said(": leading"));
    looping
        .stop
        .send(Word::StepDown(Some(1)))
        .expect("the loop runs");
    looks(&mut stood, 3);
    assert_eq!(fence.leader_term(Instant::now()), Some(1));
    let (leading, text) = looping.stopped_with(": leading");
    assert_eq!(leading, 1, "{text}");
}

/// The loop acts on a hand-over only if the replica still holds the specified term.
#[test]
fn a_hand_over_planned_under_a_term_the_replica_left_releases_nothing() {
    let elector = Elector::alone("a@127.0.0.1:1", brisk()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    let door = running.door();
    door.saw(2).expect("a term that leaves one to take");
    until("the take above the floor", || {
        fence.leader_term(Instant::now()) == Some(3)
    });
    door.hand_over(1);
    looks(&mut stood, 3);
    assert_eq!(fence.leader_term(Instant::now()), Some(3));
    door.hand_over(3);
    until("the take after the hand-over of the term held", || {
        fence.leader_term(Instant::now()) == Some(4)
    });
    running.stop();
    ended(running);
}

#[test]
fn a_replica_with_no_standby_that_is_told_to_leave_waits_one_lease_duration_and_leads_again_above()
{
    let lease = MemoryLease::new();
    let settings = brisk();
    let elector = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    until("the line of leading", || looping.said(": leading"));

    let word = Instant::now();
    looping
        .stop
        .send(Word::StepDown(Some(7)))
        .expect("the loop runs");
    until("the leave", || {
        *stood.borrow()
            == ElectionObservation {
                holder: String::new(),
                term: 7,
                looked: true,
                takeovers: [0; 2],
            }
    });
    assert_eq!(fence.leader_term(Instant::now()), None);
    // The hold applies even when no standby is watching the shared lease.
    until("the retake", || {
        fence.leader_term(Instant::now()) == Some(8)
    });
    let out = word.elapsed();
    assert!(
        out >= settings.duration,
        "led again {out:?} after the word, inside its hold"
    );
    until("the standing after the retake", || {
        stood.borrow().holder == "a@127.0.0.1:1"
    });
    assert_eq!(stood.borrow().term, 8);
    let (waits, text) =
        looping.stopped_with("the lease stands free and this replica waits its turn");
    assert_eq!(waits, 1, "{text}");
    let line = text
        .lines()
        .find(|line| line.contains("waits its turn"))
        .expect("the waiting line");
    assert!(
        line.contains(" INFO "),
        "a turn waited out is no warning: {line}"
    );
    assert_eq!(
        text.matches("stepped down; the lease is released").count(),
        1,
        "{text}"
    );
    assert_eq!(text.matches(": leading").count(), 2, "{text}");
    assert!(!text.contains("the lease's record is gone"), "{text}");
    assert!(!text.contains("the lease's term is under"), "{text}");
}

#[test]
fn a_replica_that_waits_its_turn_names_nobody_over_a_record_that_ran_out() {
    let mut lease = MemoryLease::new();
    let elector = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    looping
        .stop
        .send(Word::StepDown(Some(7)))
        .expect("the loop runs");
    until("the leave", || stood.borrow().term == 7);
    // The unrenewed record expires on the replica's clock after five renew periods.
    // The replica then follows nobody and its longer hold still prevents a take.
    let released = lease.read().expect("a read").expect("the release");
    assert!(released.is_released());
    let ran_out = LeaseRecord {
        holder: "x@127.0.0.1:9".to_owned(),
        term: 8,
        acquired_at_micros: released.renewed_at_micros + 1,
        renewed_at_micros: released.renewed_at_micros + 1,
        duration_ms: 100,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(Some(&released), &ran_out).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    until("the record that ran out names nobody", || {
        *stood.borrow()
            == ElectionObservation {
                holder: String::new(),
                term: 8,
                looked: true,
                takeovers: [0; 2],
            }
    });
    assert_eq!(fence.leader_term(Instant::now()), None);
    until("the retake above the record that ran out", || {
        fence.leader_term(Instant::now()) == Some(9)
    });
    let (waits, text) =
        looping.stopped_with("the lease stands free and this replica waits its turn");
    assert!(waits >= 1, "{text}");
}

#[test]
fn a_replica_that_waits_its_turn_counts_a_term_it_read_in_a_release() {
    // Model a standby taking and releasing between looks during the hold. The replica
    // learns term 8 from the release alone, ruling out the restored holder at term 7.
    let mut lease = MemoryLease::new();
    let elector = Elector::new(Box::new(lease.clone()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    looping
        .stop
        .send(Word::StepDown(Some(7)))
        .expect("the loop runs");
    until("the leave", || stood.borrow().term == 7);
    let released = lease.read().expect("a read").expect("the release");
    assert!(released.is_released());
    let later = LeaseRecord {
        term: 8,
        renewed_at_micros: released.renewed_at_micros + 1,
        duration_ms: 0,
        ..released.clone()
    };
    assert_eq!(
        lease.write(Some(&released), &later).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    until("the term read in the release is counted", || {
        *stood.borrow()
            == ElectionObservation {
                holder: String::new(),
                term: 8,
                looked: true,
                takeovers: [0; 2],
            }
    });
    let restored = LeaseRecord {
        holder: "x@127.0.0.1:9".to_owned(),
        term: 7,
        acquired_at_micros: later.renewed_at_micros + 1,
        renewed_at_micros: later.renewed_at_micros + 1,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(Some(&later), &restored).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    until("the line of the fallen term", || {
        looping.said("the lease's term is under the highest")
    });
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 8,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (fallen, text) = looping.stopped_with("the lease's term is under the highest");
    assert_eq!(fallen, 1, "{text}");
}

#[test]
fn a_term_told_stands_over_a_release_read_under_a_lower_term() {
    // The minute-long release wait keeps a take from masking the reported floor.
    let free = LeaseRecord {
        term: 3,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &free).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let follower = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", brisk())
        .expect("the settings are in order");
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(follower, standing);
    until("the term read in the release", || stood.borrow().term == 3);
    looping
        .stop
        .send(Word::StepDown(Some(9)))
        .expect("the loop runs");
    until("the term counted", || stood.borrow().term == 9);
    looks(&mut stood, 5);
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (gone, text) = looping.stopped_with("the lease's record is gone or names no holder");
    assert_eq!(gone, 1, "{text}");
}

#[test]
fn a_replica_told_to_leave_inside_its_takes_wait_says_only_that_it_waits() {
    // Seeing its own release while waiting does not warrant a missing-record warning.
    let elector = Elector::new(Box::new(MemoryLease::new()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the line of the take", || {
        looping.said("took a lease with no holder to wait for")
    });
    looping
        .stop
        .send(Word::StepDown(None))
        .expect("the loop runs");
    until("the line of the wait", || looping.said("waits its turn"));
    let (gone, text) = looping.stopped_with("the lease's record is gone");
    assert_eq!(gone, 0, "{text}");
}

#[test]
fn a_word_past_the_door_that_leaves_no_term_to_take_counts_nothing() {
    // Send directly to the loop because the door would reject this term before sending.
    let elector = Elector::new(Box::new(MemoryLease::new()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = elector.fence();
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    looping
        .stop
        .send(Word::StepDown(Some(TERM_CEILING - 1)))
        .expect("the loop runs");
    until("the line of the refusal", || {
        looping.said("the word is refused")
    });
    looks(&mut stood, 3);
    assert_eq!(fence.leader_term(Instant::now()), Some(1));
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: "a@127.0.0.1:1".to_owned(),
            term: 1,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (refused, text) = looping.stopped_with("the word is refused");
    assert_eq!(refused, 1, "{text}");
    assert!(!text.contains("stepped down;"), "{text}");
}

#[test]
fn a_term_said_to_a_follower_is_counted_and_its_take_is_above_it() {
    // The minute-long duration rules out expiry as the cause of the take.
    let held = LeaseRecord {
        holder: "x@127.0.0.1:8".to_owned(),
        term: 5,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let follower = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", brisk())
        .expect("the settings are in order");
    let fence = follower.fence();
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let looping = looping(follower, standing);
    until("the first look", || stood.borrow().holder == held.holder);

    // The reported floor leaves the lease in place. No write put this holder at term 9.
    looping
        .stop
        .send(Word::StepDown(Some(9)))
        .expect("the loop runs");
    until("the term counted", || {
        *stood.borrow()
            == ElectionObservation {
                holder: String::new(),
                term: 9,
                looked: true,
                takeovers: [0; 2],
            }
    });
    // Repeated looks at the lower-term holder log once per streak.
    looks(&mut stood, 5);
    assert!(stood.borrow().holder.is_empty());
    assert_eq!(stood.borrow().term, 9);
    assert_eq!(lease.read().expect("a read"), Some(held.clone()));
    // Receiving a floor as a follower imposes no hold on this take.
    let released = LeaseRecord {
        holder: String::new(),
        duration_ms: 0,
        ..held.clone()
    };
    assert_eq!(
        lease.write(Some(&held), &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    until("the take", || fence.leader_term(Instant::now()) == Some(10));
    let (under, text) =
        looping.stopped_with("the lease's term is under the highest this replica saw or was told");
    assert_eq!(under, 1, "{text}");
    assert!(!text.contains("stepped down"), "{text}");
    assert!(!text.contains("waits its turn"), "{text}");
}

/// The minute between looks isolates the standing published at the word.
#[test]
fn a_term_said_to_a_follower_stands_before_its_next_step() {
    let held = LeaseRecord {
        holder: "x@127.0.0.1:8".to_owned(),
        term: 3,
        duration_ms: 60_000,
        ..LeaseRecord::default()
    };
    let mut lease = MemoryLease::new();
    assert_eq!(
        lease.write(None, &held).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let follower = Elector::new(Box::new(lease), "b@127.0.0.1:2", unhurried())
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(follower, standing);
    until("the first look", || stood.borrow().holder == held.holder);
    looping
        .stop
        .send(Word::StepDown(Some(9)))
        .expect("the loop runs");
    until("the term said", || stood.borrow().term == 9);
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (stepped, text) = looping.stopped_with("stepped down");
    assert_eq!(stepped, 0, "{text}");
}

/// The word carries no term. Only the reread after the moved write can supply term 9.
#[test]
fn a_release_read_again_at_a_word_is_counted_before_the_next_step() {
    let store = Losable::default();
    let holder = Elector::new(Box::new(store.clone()), "a@127.0.0.1:1", unhurried())
        .expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(holder, standing);
    until("the take", || stood.borrow().holder == "a@127.0.0.1:1");
    store.ahead([Ahead::Write(LeaseRecord {
        term: 9,
        ..LeaseRecord::default()
    })]);
    looping
        .stop
        .send(Word::StepDown(None))
        .expect("the loop runs");
    until("the word taken", || stood.borrow().holder.is_empty());
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: String::new(),
            term: 9,
            looked: true,
            takeovers: [0; 2],
        }
    );
    let (stepped, text) = looping.stopped_with("stepped down; the lease is released");
    assert_eq!(stepped, 1, "{text}");
}

#[test]
fn a_release_that_fails_at_the_word_is_tried_again_at_the_next_step_with_nobody_named() {
    let lease = MemoryLease::new();
    let releases = Arc::new(Mutex::new(Vec::new()));
    let store = FailsReleases {
        lease: lease.clone(),
        failing: 2,
        stalled: Duration::ZERO,
        releases: Arc::clone(&releases),
    };
    let elector =
        Elector::new(Box::new(store), "a@127.0.0.1:1", brisk()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping(elector, standing);
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    until("the line of leading", || looping.said(": leading"));

    // Until release, the fence stays closed and retries take the place of renewals.
    looping
        .stop
        .send(Word::StepDown(None))
        .expect("the loop runs");
    until("the release", || {
        lease
            .clone()
            .read()
            .expect("a read")
            .is_some_and(|record| record.is_released())
    });
    assert_eq!(fence.leader_term(Instant::now()), None);
    assert_eq!(releases.lock().len(), 3);
    assert!(stood.borrow().holder.is_empty());
    let (failed, text) = looping
        .stopped_with("stepped down; the release failed and is tried again at the next step");
    assert_eq!(failed, 1, "{text}");
    assert_eq!(text.matches(": leading").count(), 1, "{text}");
}

#[test]
fn the_highest_term_a_word_may_say_leaves_the_last_term_to_take() {
    let elector = Elector::new(Box::new(MemoryLease::new()), "a@127.0.0.1:1", brisk())
        .expect("the settings are in order");
    let fence = elector.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    running
        .door()
        .saw(TERM_CEILING - 2)
        .expect("the last term a word may say");
    until("the retake", || {
        fence.leader_term(Instant::now()) == Some(TERM_CEILING - 1)
    });
    running.stop();
    ended(running);
}

#[test]
fn a_term_said_at_the_door_is_the_handles_word() {
    let elector = Elector::alone("a@127.0.0.1:1", brisk()).expect("the settings are in order");
    let fence = elector.fence();
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the first lead", || {
        fence.leader_term(Instant::now()) == Some(1)
    });
    running
        .door()
        .saw(7)
        .expect("a term that leaves one to take");
    until("the retake above the term said", || {
        fence.leader_term(Instant::now()) == Some(8)
    });
    running.stop();
    ended(running);
}

#[test]
fn the_door_refuses_a_term_that_leaves_none_to_take() {
    let (door, said) = Said::door();
    let refused = door
        .saw(TERM_CEILING - 1)
        .expect_err("no term is left to take");
    assert!(
        matches!(refused, ElectError::Term(next) if next == TERM_CEILING),
        "{refused}"
    );
    assert!(said.terms().is_empty(), "no word is said");
}

#[test]
fn a_term_that_leaves_none_to_take_is_refused_at_the_door() {
    let elector = Elector::new(
        Box::new(MemoryLease::new()),
        "a@127.0.0.1:1",
        ElectionSettings::default(),
    )
    .expect("the settings are in order");
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = start(elector, Arc::new(MemoryStore::new()), standing).expect("a thread");
    let refused = running
        .door()
        .saw(TERM_CEILING - 1)
        .expect_err("no term is left to take");
    assert!(
        matches!(refused, ElectError::Term(next) if next == TERM_CEILING),
        "{refused}"
    );
    running.stop();
    ended(running);
}
