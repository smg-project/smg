//! Renewal periods run from step start. A slow write can leave a replica holding the lease
//! with its fence already closed.

use super::*;

struct Slow {
    samples: u32,
    closed: u32,
    unnamed: u32,
    began: Vec<Instant>,
    /// The failed steps the loop counted up to the stop.
    failed: [u64; 3],
}

/// The fence margin is the smaller of half the deadline and the deadline minus the period.
/// Both equal one period here.
fn led_over_a_slow_store(period: Duration, takes: Duration, renewals: u32) -> Slow {
    let identity = "a@127.0.0.1:1";
    let began = Arc::new(Mutex::new(Vec::new()));
    let store = WritesSlowly {
        lease: MemoryLease::new(),
        takes,
        slow: Arc::new(AtomicBool::new(true)),
        began: Arc::clone(&began),
    };
    let settings = ElectionSettings {
        duration: period * 3,
        renew_period: period,
        renew_deadline: period * 2,
    };
    let candidate =
        Elector::new(Box::new(store), identity, settings).expect("the settings are in order");
    let fence = candidate.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let running = start(candidate, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take", || {
        fence.leader_term(Instant::now()) == Some(1) && stood.borrow().holder == identity
    });
    // Readiness and the Leader answer depend on these two observations.
    let through = Instant::now() + period * renewals + takes;
    let (mut samples, mut closed, mut unnamed) = (0_u32, 0_u32, 0_u32);
    while Instant::now() < through {
        samples += 1;
        closed += u32::from(fence.leader_term(Instant::now()).is_none());
        unnamed += u32::from(stood.borrow().holder != identity);
        thread::sleep(Duration::from_millis(5));
    }
    // Exclude the release, which can follow the last step immediately at stop.
    let began = began.lock().clone();
    let failed = running.failed_steps().read();
    running.stop();
    ended(running);
    Slow {
        samples,
        closed,
        unnamed,
        began,
        failed,
    }
}

#[test]
fn a_leader_whose_renewals_take_under_the_margin_never_closes_its_fence() {
    unheld(
        "a slow store under the margin",
        Duration::from_secs(1),
        renewals_under_the_margin,
    );
}

#[expect(
    clippy::print_stdout,
    reason = "the case reports its row on stdout under --nocapture"
)]
fn renewals_under_the_margin() {
    // A 1.5 s write leaves 1 s of slack. Waiting 2.5 s from its return would put the next
    // renewal 5.5 s after the previous stamp, closing the fence for 0.5 s each cycle.
    let period = Duration::from_millis(2500);
    let slow = led_over_a_slow_store(period, Duration::from_millis(1500), 3);
    let (samples, closed, unnamed) = (slow.samples, slow.closed, slow.unnamed);
    // The page's row reads this line.
    println!("SLOW_STORE samples={samples} closed={closed} unnamed={unnamed}");
    // Check the spacing floor first. Host delays cannot excuse writes too close together.
    for pair in slow.began.windows(2) {
        let apart = pair[1].duration_since(pair[0]);
        assert!(apart >= period * 9 / 10, "two writes {apart:?} apart");
    }
    bound!(
        (closed, unnamed) == (0, 0),
        "{closed} closed and {unnamed} unnamed of {samples} samples"
    );
    bound!(
        slow.failed == [0; 3],
        "a renewal on time counted as a failed step: {:?}",
        slow.failed
    );
    bound!(slow.began.len() >= 4, "the take and three renewals");
}

#[test]
fn the_loop_holds_the_fence_just_under_the_margin_and_follows_a_slow_step_at_once() {
    unheld(
        "a slow store just under the margin",
        Duration::from_millis(500),
        just_under_the_margin,
    );
}

fn just_under_the_margin() {
    // This leaves 0.5 s of slack. Adding even half the write time to the period would put
    // the renewal 0.25 s past the deadline.
    let slow = led_over_a_slow_store(Duration::from_millis(2000), Duration::from_millis(1500), 1);
    bound!(
        (slow.closed, slow.unnamed) == (0, 0),
        "{} closed and {} unnamed of {} samples",
        slow.closed,
        slow.unnamed,
        slow.samples
    );

    // A step lasting at least a period leaves no scheduled wait. Use the closest pair to limit
    // the effect of host delays.
    let period = Duration::from_millis(200);
    let takes = Duration::from_millis(300);
    let began = Arc::new(Mutex::new(Vec::new()));
    let store = WritesSlowly {
        lease: MemoryLease::new(),
        takes,
        slow: Arc::new(AtomicBool::new(true)),
        began: Arc::clone(&began),
    };
    let settings = ElectionSettings {
        duration: period * 3,
        renew_period: period,
        renew_deadline: period * 2,
    };
    let candidate = Elector::new(Box::new(store), "a@127.0.0.1:1", settings)
        .expect("the settings are in order");
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let running = start(candidate, Arc::new(MemoryStore::new()), standing).expect("a thread");
    until("the take and four renewals", || began.lock().len() >= 5);
    let began = began.lock().clone();
    running.stop();
    ended(running);
    let closest = began
        .windows(2)
        .map(|pair| pair[1].duration_since(pair[0]))
        .min()
        .expect("five writes began");
    assert!(
        closest >= takes,
        "a write began {closest:?} after the one before it"
    );
    assert!(
        closest < takes + period / 2,
        "the closest two writes began {closest:?} apart: a step of {takes:?} was not followed at once"
    );
}

#[test]
fn a_take_whose_write_returned_past_its_renew_deadline_says_so() {
    unheld(
        "a take over a slow store",
        Duration::from_millis(100),
        a_late_take_says_so,
    );
}

fn a_late_take_says_so() {
    const LATE: &str = "a renewal landed on a fence that had closed";
    // The simulated delay is 100 ms past the renew deadline and 100 ms short of the lease
    // duration. The second candidate needs an unchanged record for that full duration.
    let period = Duration::from_millis(200);
    let takes = Duration::from_millis(500);
    let settings = ElectionSettings {
        duration: period * 3,
        renew_period: period,
        renew_deadline: period * 2,
    };
    // Waiting out this holder lets the take's window start at the beginning of the step.
    let mut lease = MemoryLease::new();
    let gone = LeaseRecord {
        holder: "x@127.0.0.1:8".to_owned(),
        term: 1,
        duration_ms: 600,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &gone).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let taker = "a@127.0.0.1:1";
    let slow = Arc::new(AtomicBool::new(true));
    let began = Arc::new(Mutex::new(Vec::new()));
    let store = WritesSlowly {
        lease: lease.clone(),
        takes,
        slow: Arc::clone(&slow),
        began: Arc::clone(&began),
    };
    let candidate =
        Elector::new(Box::new(store), taker, settings).expect("the settings are in order");
    let fence = candidate.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let asked = names_of("a", "127.0.0.1:1", &candidate, &stood);
    let taking = looping(candidate, standing);
    // Read before the first renewal returns so its log cannot mask a silent take.
    until("the take", || stood.borrow().holder == taker);
    let at_take = String::from_utf8_lossy(&taking.lines.0.lock()).into_owned();
    let read = Instant::now();
    until("the first renewal's write", || began.lock().len() >= 2);
    let (take_began, renewal_began) = {
        let began = began.lock();
        (began[0], began[1])
    };
    bound!(
        read < renewal_began + takes,
        "the take's lines were read after the first renewal returned"
    );

    let other = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", settings)
        .expect("the settings are in order");
    let second = other.fence();
    let (standing, stood) = watch::channel(ElectionObservation::default());
    let second_asked = names_of("b", "127.0.0.1:2", &other, &stood);
    let waiting = looping(other, standing);
    let (mut samples, mut open, mut moved, mut second_open) = (0_u32, 0_u32, 0_u32, 0_u32);
    let mut first_line = None;
    while began.lock().len() < 6 && moved == 0 {
        assert!(
            read.elapsed() < Duration::from_secs(20),
            "four slow renewals did not begin in 20 s"
        );
        samples += 1;
        open += u32::from(fence.leader_term(Instant::now()).is_some());
        second_open += u32::from(second.leader_term(Instant::now()).is_some());
        let holder = lease.read().expect("a read").map(|record| record.holder);
        moved += u32::from(holder.as_deref() != Some(taker));
        if first_line.is_none() && taking.said(LATE) {
            first_line = Some(renewal_began.elapsed());
        }
        thread::sleep(Duration::from_millis(5));
    }
    let through = renewal_began.elapsed();
    let (late, led) = (taking.count(LATE), taking.count(": leading"));
    // Compare the addresses the replicas give in refusals while both fences are closed.
    let named = (
        asked.leader_elsewhere().address,
        second_asked.leader_elsewhere().address,
    );

    // The fence can reopen on the first renewal that returns within its window.
    slow.store(false, Ordering::SeqCst);
    until("the lead once the store answers", || {
        moved > 0 || fence.leader_term(Instant::now()) == Some(2)
    });
    until("the line of leading", || {
        moved > 0 || taking.said(": leading")
    });
    // The second candidate first: the taker's stop gives the lease up.
    let (second_led, heard) = waiting.stopped_with(": leading");
    let (_, said) = taking.stopped_with(": leading");

    // During the slowdown, expect one late renewal warning per streak and no leadership claim.
    bound!(
        (moved, second_open, second_led) == (0, 0, 0),
        "a second candidate took the lease: {moved} samples named another holder and \
         {second_open} read its fence open of {samples}: {heard}"
    );
    assert_eq!(
        open, 0,
        "the taker's fence read open in {open} of {samples} samples: {said}"
    );
    assert_eq!((late, led), (1, 0), "{said}");
    assert_eq!(
        named,
        (String::new(), "127.0.0.1:1".to_owned()),
        "the addresses the taker and the second candidate name"
    );
    let took = renewal_began.duration_since(take_began);
    let deadline = settings.renew_deadline;
    let told = at_take
        .lines()
        .filter(|line| !line.contains(": following"))
        .count();
    assert!(
        told >= 1,
        "the take's write returned {took:?} after it began, past the renew deadline of \
         {deadline:?}, and the taker's log holds no line of it. Through {through:?} behind the \
         take, at each of {samples} samples, the lease named the taker, its fence read closed \
         and the second candidate's fence read closed. The taker named the leader at \
         {:?} and the second candidate at {:?}. The taker's first line came \
         {first_line:?} behind the take's return. The taker's lines at the take:\n{at_take}\
         its lines in all:\n{said}the second candidate's lines:\n{heard}",
        named.0,
        named.1
    );
}

fn names_of(
    id: &str,
    address: &str,
    elector: &Elector,
    stood: &watch::Receiver<ElectionObservation>,
) -> super::super::Leadership {
    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    super::super::Leadership::new(
        id.to_owned(),
        address.to_owned(),
        elector,
        stood.clone(),
        log,
    )
}
