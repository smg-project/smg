use std::{sync::Arc, time::Instant};

use parking_lot::Mutex;

use super::{member, read, SECOND};
use crate::{
    engine::view::WorkerId,
    service::replication::Log,
    store::{Journal, MembershipChange, MemoryStore, Position, WorkerRow, WorkerStatus},
};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Follow {
    Restore,
    RestoreOfNoRow,
    Registration,
    RegistrationRefused,
    TermStart,
    TermStartOverNoRow,
    TermStartAtItsTake,
}

fn follows(standby: &MemoryStore, how: Follow) {
    let leader = MemoryStore::new();
    let change = leader.upsert(member("http://w0:8000"));
    let epoch = MemoryStore::epoch(&leader);
    let row = leader.row(change.id());
    let start = Position { seq: 1, term: 1 };
    match how {
        Follow::Restore => assert!(standby.restore_from(leader.checkpoint())),
        Follow::RestoreOfNoRow => assert!(standby.restore_from(MemoryStore::new().checkpoint())),
        Follow::Registration => standby.follow(Position::default(), epoch, change, row),
        Follow::RegistrationRefused => standby.follow(Position::default(), epoch + 1, change, row),
        Follow::TermStart => {
            standby.upsert(member("http://w1:8000"));
            standby.follow_term(start);
        }
        Follow::TermStartOverNoRow => standby.follow_term(start),
        Follow::TermStartAtItsTake => {
            standby.set_term(start.term);
            standby.upsert(member("http://w1:8000"));
            standby.follow_term(start);
        }
    }
}

#[test]
fn a_followed_list_is_proven_at_the_take_whatever_an_earlier_lead_held() {
    const PROVEN: [bool; 3] = [false; 3];
    const UNPROVEN: [bool; 3] = [true, false, true];
    let table = [
        (Follow::Restore, PROVEN),
        (Follow::RestoreOfNoRow, UNPROVEN),
        (Follow::Registration, PROVEN),
        (Follow::RegistrationRefused, UNPROVEN),
        (Follow::TermStart, PROVEN),
        (Follow::TermStartOverNoRow, UNPROVEN),
        (Follow::TermStartAtItsTake, UNPROVEN),
    ];
    let first = Instant::now();
    let taken = first + 10 * SECOND;
    let (mut found, mut expected) = (Vec::new(), Vec::new());
    for (how, word) in table {
        for opened in [true, false] {
            let standby = MemoryStore::new();
            standby.lead_taken(1, true);
            if opened {
                standby.lead_opened(first);
            }
            follows(&standby, how);
            standby.lead_taken(2, true);
            standby.lead_opened(taken);
            found.push((how, opened, read(&standby, taken)));
            expected.push((how, opened, word));
        }
    }
    assert_eq!(found, expected);
}

struct HostWritesAfterTheStart {
    log: Arc<Log>,
    lands: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl Journal for HostWritesAfterTheStart {
    fn member(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        change: MembershipChange,
        row: Option<&WorkerRow>,
        left: Option<&WorkerRow>,
    ) -> bool {
        self.log.member(at, term, epoch, change, row, left)
    }

    fn status(
        &self,
        at: Option<Position>,
        term: Option<u64>,
        epoch: u64,
        id: WorkerId,
        from: WorkerStatus,
        to: WorkerStatus,
        overloaded: bool,
        models: Arc<[String]>,
    ) -> bool {
        self.log
            .status(at, term, epoch, id, from, to, overloaded, models)
    }

    fn term_rose(&self, term: u64) {
        self.log.term_rose(term);
    }

    fn generation(&self, at: Option<Position>, generation: u64) {
        self.log.generation(at, generation);
    }

    fn term_followed(&self, at: Position) {
        self.log.term_followed(at);
        // Taken out before it runs: the write follows no term start itself.
        let lands = self.lands.lock().take();
        if let Some(lands) = lands {
            lands();
        }
    }

    fn head(&self) -> Position {
        self.log.head()
    }

    fn followed(&self) -> Option<u64> {
        self.log.followed()
    }

    fn led(&self) -> Option<u64> {
        self.log.led()
    }

    fn released(&self) {
        self.log.released();
    }

    fn restart(&self, at: Position) -> bool {
        self.log.restart(at).is_ok()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Register,
    HoldStart,
    HoldLaterStart,
    FollowStart,
    RegisterAfterTheStart,
    HoldWorker,
    FollowWorker,
    Take,
}

#[test]
fn a_followed_event_proves_the_list_only_where_the_replica_then_stands_in_its_leaders_history() {
    use Step::{
        FollowStart, FollowWorker, HoldLaterStart, HoldStart, HoldWorker, Register,
        RegisterAfterTheStart, Take,
    };
    const PROVEN: [bool; 3] = [false; 3];
    const UNPROVEN: [bool; 3] = [true, false, true];
    let table: [(&[Step], _); 7] = [
        (&[Register, HoldStart, FollowStart], PROVEN),
        (&[HoldStart, Register, FollowStart], UNPROVEN),
        (
            &[
                HoldStart,
                FollowStart,
                HoldLaterStart,
                Register,
                FollowStart,
            ],
            UNPROVEN,
        ),
        (&[HoldStart, RegisterAfterTheStart, FollowStart], UNPROVEN),
        (&[Register, HoldStart, Take, FollowStart], UNPROVEN),
        (&[HoldStart, FollowStart, HoldWorker, FollowWorker], PROVEN),
        (
            &[HoldStart, FollowStart, HoldWorker, Take, FollowWorker],
            PROVEN,
        ),
    ];
    let first = Instant::now();
    let taken = first + 10 * SECOND;
    let leader = MemoryStore::new();
    let change = leader.upsert(member("http://w0:8000"));
    let (epoch, row) = (MemoryStore::epoch(&leader), leader.row(change.id()));
    let (mut found, mut expected) = (Vec::new(), Vec::new());
    for (steps, word) in table {
        let log = Arc::new(Log::new(16));
        let journal = Arc::new(HostWritesAfterTheStart {
            log: Arc::clone(&log),
            lands: Mutex::default(),
        });
        let standby = Arc::new(MemoryStore::journaled(Arc::clone(&journal) as _));
        let take = |term| {
            standby.lead_taken(term, true);
            standby.set_term(term);
        };
        take(1);
        standby.lead_opened(first);
        let mut held = None;
        for &step in steps {
            match step {
                Register => {
                    standby.upsert(member("http://w1:8000"));
                }
                HoldStart | HoldLaterStart | HoldWorker => {
                    let next = Position {
                        seq: log.head().seq + 1,
                        term: if step == HoldLaterStart { 3 } else { 2 },
                    };
                    held = Some((next, log.adopt(next).expect("the place after the head")));
                }
                RegisterAfterTheStart => {
                    let standby = Arc::clone(&standby);
                    *journal.lands.lock() = Some(Box::new(move || {
                        standby.upsert(member("http://w1:8000"));
                    }));
                }
                FollowStart => {
                    let (at, _place) = held.take().expect("a place held");
                    standby.follow_term(at);
                }
                FollowWorker => {
                    let (at, _place) = held.take().expect("a place held");
                    standby.follow(at, epoch, change, row.clone());
                }
                Take => take(3),
            }
        }
        take(4);
        assert!(log.leads(4).is_ok(), "{steps:?}");
        standby.lead_opened(taken);
        found.push((steps, read(&standby, taken)));
        expected.push((steps, word));
    }
    assert_eq!(found, expected);
}

#[test]
fn an_overtaken_follow_cannot_prove_an_unsynced_takeover_while_a_later_leader_can() {
    let leader = MemoryStore::new();
    let change = leader.upsert(member("http://w0:8000"));
    let (epoch, row) = (MemoryStore::epoch(&leader), leader.row(change.id()));
    let log = Arc::new(Log::new(16));
    let standby = MemoryStore::journaled(Arc::clone(&log) as _);
    let start = Position { seq: 1, term: 2 };
    let _place = log.adopt(start).expect("first position");
    standby.follow_term(start);
    let next = Position { seq: 2, term: 2 };
    let _held = log.adopt(next).expect("second position");

    standby.lead_taken(3, false);
    standby.set_term(3);
    standby.follow(next, epoch, change, row);
    let at = Instant::now();
    assert!(
        standby.list_unproven(at),
        "stale term-2 follow proved term 3"
    );

    let later = Position {
        seq: log.head().seq + 1,
        term: 4,
    };
    let _later_place = log.adopt(later).expect("later term start");
    standby.follow_term(later);
    assert!(!standby.list_unproven(at));

    standby.lead_taken(4, false);
    assert!(!standby.list_unproven(at));
}
