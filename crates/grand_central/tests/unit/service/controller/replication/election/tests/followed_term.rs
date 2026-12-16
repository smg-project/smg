//! If the log followed a term at or above the take, another replica led that term.

use super::*;

/// Capture the published holder as each release write begins, before the lease changes.
struct SeesStanding {
    lease: MemoryLease,
    stood: watch::Receiver<ElectionObservation>,
    releases: Arc<Mutex<Vec<(String, u64)>>>,
}

impl LeaseBackend for SeesStanding {
    fn read(&mut self) -> Result<Option<LeaseRecord>, ElectError> {
        self.lease.read()
    }

    fn write(
        &mut self,
        expected: Option<&LeaseRecord>,
        record: &LeaseRecord,
    ) -> Result<ConditionalWriteOutcome, ElectError> {
        if record.holder.is_empty() {
            let named = self.stood.borrow().holder.clone();
            self.releases.lock().push((named, record.term));
        }
        self.lease.write(expected, record)
    }

    fn place(&self) -> String {
        self.lease.place()
    }
}

/// Following under the applier's position raises the store term too. Restarting only
/// the log leaves the store term for the take.
fn followed_as_a_standby(term: u64) -> Arc<MemoryStore> {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let at = Position { seq: 1, term };
    {
        let _place = log.adopt(at).expect("a place the log takes");
        store.follow_term(at);
    }
    assert_eq!((store.term(), store.followed()), (term, Some(term)));
    store
}

/// If a higher term fits, step down before publishing the result of this election step.
/// Release under the greater of the acquired and followed terms. At equality, pass no
/// term to the elector because a holder told its own term stays.
fn a_take_under_a_followed_term_is_left(
    store: Arc<MemoryStore>,
    followed_term: u64,
    said: Option<u64>,
    next: u64,
) {
    let name = "b@127.0.0.1:2";
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let releases = Arc::new(Mutex::new(Vec::new()));
    let lease = SeesStanding {
        lease: MemoryLease::new(),
        stood: stood.clone(),
        releases: Arc::clone(&releases),
    };
    let candidate =
        Elector::new(Box::new(lease), name, brisk()).expect("the settings are in order");
    let looping = looping_over(candidate, Arc::clone(&store), standing);
    // After stepping down, this candidate must wait one lease duration before taking again.
    until("the take above the followed term", || {
        stood.borrow().holder == name
    });
    assert_eq!(stood.borrow().term, next);
    assert_eq!(store.term(), next);
    assert_eq!(store.followed(), None);
    assert_eq!(*releases.lock(), [(String::new(), followed_term)]);
    until("the line of the lead", || looping.said(": leading"));
    let (warned, text) = looping.stopped_with("started no term");
    assert_eq!(warned, 1, "{text}");
    let count = |what: &str| lines_with(&text, what);
    assert_eq!(count(&format!("followed={followed_term}")), 1, "{text}");
    assert_eq!(left_under(&text), [said], "{text}");
    assert_eq!(count(": leading"), 1, "{text}");
    assert_eq!(count("no holder to wait for"), 0, "{text}");
}

#[test]
fn a_take_under_a_term_its_log_followed_is_left_for_a_take_above_that_term() {
    a_take_under_a_followed_term_is_left(followed(5), 5, Some(5), 6);
}

#[test]
fn a_take_at_the_term_its_log_followed_is_left_with_no_term_said() {
    a_take_under_a_followed_term_is_left(followed(1), 1, None, 2);
}

/// A lower take cannot lower the store term. The log still determines which term was followed.
#[test]
fn a_take_under_a_term_its_store_followed_as_a_standby_is_left() {
    a_take_under_a_followed_term_is_left(followed_as_a_standby(5), 5, Some(5), 6);
}

/// Check the followed term itself. Checking its successor would rule out the last valid take.
#[test]
fn a_take_under_the_term_below_the_last_one_is_left_for_the_last_term() {
    let below = TERM_CEILING - 2;
    a_take_under_a_followed_term_is_left(followed(below), below, Some(below), below + 1);
}

/// A private lease has no rival, so a retry need not wait for the minute-long renewal period.
#[test]
fn a_replica_alone_takes_again_at_once_above_the_term_its_log_followed() {
    let name = "a@127.0.0.1:1";
    let store = followed(5);
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping_over(elector, Arc::clone(&store), standing);
    until("the retake above the followed term", || {
        store.term() == 6 && stood.borrow().holder == name
    });
    assert_eq!(stood.borrow().term, 6);
    assert_eq!(store.followed(), None);
    until("the line of the lead", || looping.said(": leading"));
    let (said, text) = looping.stopped_with(RETAKES);
    assert_eq!(said, 1, "{text}");
    assert_eq!(text.matches("started no term").count(), 1, "{text}");
    assert_eq!(text.matches(": leading").count(), 1, "{text}");
}

#[test]
fn a_replica_alone_takes_again_at_once_at_the_term_its_log_followed() {
    let name = "a@127.0.0.1:1";
    let store = followed(1);
    let elector = Elector::alone(name, unhurried()).expect("the settings are in order");
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let looping = looping_over(elector, Arc::clone(&store), standing);
    until("the retake above the followed term", || {
        store.term() == 2 && stood.borrow().holder == name
    });
    assert_eq!(stood.borrow().term, 2);
    assert_eq!(store.followed(), None);
    until("the line of the lead", || looping.said(": leading"));
    let (said, text) = looping.stopped_with(RETAKES);
    assert_eq!(said, 1, "{text}");
    assert_eq!(left_under(&text), [None], "{text}");
    assert_eq!(text.matches("started no term").count(), 1, "{text}");
    assert_eq!(text.matches(": leading").count(), 1, "{text}");
}

/// With no successor to the followed term, the loop keeps the lease until stop.
/// The standing names the holder, but its log starts no term and renewals cannot open the fence.
fn a_take_under_the_last_term_keeps_its_lease(released: Option<u64>) {
    let name = "b@127.0.0.1:2";
    let last = TERM_CEILING - 1;
    let store = followed(last);
    let mut held = MemoryLease::new();
    if let Some(term) = released {
        let released = LeaseRecord {
            term,
            ..LeaseRecord::default()
        };
        assert_eq!(
            held.write(None, &released).expect("a write"),
            ConditionalWriteOutcome::Done
        );
    }
    let taken = released.map_or(1, |term| term + 1);
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let releases = Arc::new(Mutex::new(Vec::new()));
    let lease = SeesStanding {
        lease: held,
        stood: stood.clone(),
        releases: Arc::clone(&releases),
    };
    let candidate =
        Elector::new(Box::new(lease), name, brisk()).expect("the settings are in order");
    let looping = looping_over(candidate, Arc::clone(&store), standing);
    until("the take", || stood.borrow().holder == name);
    // Thirty looks span more than the 400 ms a take would normally wait to lead.
    looks(&mut stood, 30);
    assert_eq!(
        *stood.borrow(),
        ElectionObservation {
            holder: name.to_owned(),
            term: taken,
            looked: true,
            takeovers: [u64::from(released.is_some()), 0],
        }
    );
    assert_eq!(store.term(), taken);
    assert_eq!(store.followed(), Some(last));
    assert!(releases.lock().is_empty());
    let (said, text) = looping.stopped_with("the election refused the term the log followed");
    assert_eq!(said, 1, "{text}");
    assert_eq!(text.matches("started no term").count(), 1, "{text}");
    assert_eq!(text.matches("stepped down").count(), 0, "{text}");
    assert_eq!(text.matches(": leading").count(), 0, "{text}");
}

#[test]
fn a_followed_term_that_leaves_none_to_take_keeps_the_replica_on_its_lease() {
    a_take_under_the_last_term_keeps_its_lease(None);
}

/// Even at equality the loop must check whether any replica could retake a released lease.
#[test]
fn a_take_at_the_last_term_its_log_followed_keeps_the_replica_on_its_lease() {
    a_take_under_the_last_term_keeps_its_lease(Some(TERM_CEILING - 2));
}

#[test]
fn a_take_above_the_term_its_log_followed_leaves_nothing() {
    let name = "b@127.0.0.1:2";
    let store = followed(5);
    let mut held = MemoryLease::new();
    let released = LeaseRecord {
        term: 7,
        ..LeaseRecord::default()
    };
    assert_eq!(
        held.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let releases = Arc::new(Mutex::new(Vec::new()));
    let lease = SeesStanding {
        lease: held,
        stood: stood.clone(),
        releases: Arc::clone(&releases),
    };
    let candidate =
        Elector::new(Box::new(lease), name, brisk()).expect("the settings are in order");
    let looping = looping_over(candidate, Arc::clone(&store), standing);
    until("the take", || stood.borrow().holder == name);
    looks(&mut stood, 3);
    assert_eq!(stood.borrow().term, 8);
    assert_eq!(store.term(), 8);
    assert_eq!(store.followed(), None);
    assert!(releases.lock().is_empty());
    let (said, text) = looping.stopped_with("started no term");
    assert_eq!(said, 0, "{text}");
    assert_eq!(text.matches("stepped down").count(), 0, "{text}");
}

#[test]
fn a_hand_over_of_the_term_held_before_leaves_a_kept_lease_alone() {
    let name = "b@127.0.0.1:2";
    let mut lease = MemoryLease::new();
    let released = LeaseRecord {
        term: 1,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let mut candidate =
        Elector::new(Box::new(lease.clone()), name, brisk()).expect("the settings are in order");
    let tick = candidate.tick(Instant::now()).expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 2 });
    assert!(candidate.release().expect("a release"));
    assert_eq!(candidate.fence().term(), 2);
    // Process the term 2 hand-over after taking term 3, which the log cannot start.
    let store = followed(TERM_CEILING - 1);
    let (standing, mut stood) = watch::channel(ElectionObservation::default());
    let words = vec![Word::HandOver(2, None)];
    let looping = looping_behind(candidate, Arc::clone(&store), standing, words);
    until("the take", || stood.borrow().holder == name);
    looks(&mut stood, 3);
    let record = lease.read().expect("a read").expect("a record");
    assert_eq!(
        (record.holder.as_str(), record.term, record.is_released()),
        (name, 3, false)
    );
    looping.stopped_with("");
}
