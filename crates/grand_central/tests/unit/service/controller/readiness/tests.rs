use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant},
};

use tokio::sync::watch;

use super::{channel, timed, Phase, Readiness, Sample, State};
use crate::{
    engine::view::WorkerId,
    service::{
        controller::replication::{
            election::ElectionObservation,
            standby::{Lag, LagWriter},
        },
        elector::{ElectionSettings, Elector, Fence, MemoryLease, TickOutcome},
        replication::{Event, Log, LogPositionLost},
    },
    store::{Journal, MembershipChange},
};

pub(crate) fn detached(
    fence: Arc<Fence>,
    steps: watch::Receiver<ElectionObservation>,
    lag: Arc<Lag>,
) -> (watch::Sender<Phase>, Readiness) {
    channel(fence, steps, lag, Arc::new(Log::new(1)))
}

pub(crate) fn fenced() -> (
    Elector,
    watch::Sender<Phase>,
    watch::Sender<ElectionObservation>,
    Readiness,
) {
    let (elector, phase, steps, readiness, _) = fenced_written();
    (elector, phase, steps, readiness)
}

fn over(
    elector: Elector,
) -> (
    Elector,
    watch::Sender<Phase>,
    watch::Sender<ElectionObservation>,
    Readiness,
) {
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Lag::new(BOUND).1);
    (elector, phase, steps, readiness)
}

fn fenced_written() -> (
    Elector,
    watch::Sender<Phase>,
    watch::Sender<ElectionObservation>,
    Readiness,
    LagWriter,
) {
    let elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the default settings are in order");
    let (steps, stepped) = watch::channel(ElectionObservation::default());
    let (writer, lag) = Lag::new(BOUND);
    writer.of_one_take();
    let (phase, readiness) = detached(elector.fence(), stepped, lag);
    (elector, phase, steps, readiness, writer)
}

const BOUND: Duration = Duration::from_secs(60);

const HOUR: Duration = Duration::from_secs(3600);

fn last_instant() -> Instant {
    let mut last = Instant::now();
    let mut step = Duration::MAX;
    while !step.is_zero() {
        match last.checked_add(step) {
            Some(next) => last = next,
            None => step /= 2,
        }
    }
    assert_eq!(last.checked_add(Duration::from_nanos(1)), None);
    last
}

#[test]
fn a_leader_and_a_follower_are_ready_and_every_state_has_a_name() {
    assert!(State::Leader.is_ready());
    assert!(State::Follower.is_ready());
    assert!(!State::Starting.is_ready());
    assert!(!State::Draining.is_ready());
    assert!(!State::Syncing.is_ready());
    assert_eq!(
        State::ALL.map(State::as_str),
        ["starting", "leader", "syncing", "follower", "draining"]
    );
}

#[test]
fn the_role_is_the_fences_at_the_instant_of_the_read() {
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(100),
        renew_deadline: Duration::from_millis(400),
    };
    let (mut elector, phase, _steps, readiness) = over(
        Elector::new(
            Box::new(MemoryLease::new()),
            "controller-0@127.0.0.1:1",
            settings,
        )
        .expect("the settings are in order"),
    );
    assert_eq!(readiness.state(), State::Starting);

    phase.send_replace(Phase::Serving);
    assert_eq!(readiness.state(), State::Follower);

    // The renewals run ahead of the clock, each just short of the deadline the last stamped, so the
    // fence stays open seconds past the opening.
    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(readiness.state(), State::Follower);
    let mut renewed = taken;
    for _ in 0..10 {
        renewed += settings.renew_deadline - Duration::from_millis(10);
        assert_eq!(
            elector.tick(renewed).expect("the renewal"),
            TickOutcome::Renewed { term: 1 }
        );
        assert_eq!(readiness.state(), State::Follower);
    }
    thread::sleep(settings.renew_deadline);
    assert_eq!(readiness.state(), State::Leader);

    phase.send_replace(Phase::Draining);
    assert_eq!(readiness.state(), State::Draining);
}

#[test]
fn the_tellers_read_names_the_fences_term_from_the_take_until_the_drain() {
    fn take(elector: &mut Elector, term: u64) {
        let deadline = ElectionSettings::default().renew_deadline;
        let mut renewed = Instant::now();
        assert_eq!(
            elector.tick(renewed).expect("the take"),
            TickOutcome::Acquired { term }
        );
        for _ in 0..10 {
            renewed += deadline - Duration::from_millis(10);
            assert_eq!(
                elector.tick(renewed).expect("the renewal"),
                TickOutcome::Renewed { term }
            );
        }
    }
    let (mut elector, phase, _steps, readiness) = fenced();
    assert_eq!(readiness.led().0, None, "no lease is held");

    take(&mut elector, 1);
    assert_eq!(readiness.state(), State::Starting);
    assert_eq!(
        readiness.led().0,
        Some(1),
        "a serve still starting leads the term its fence holds"
    );
    assert!(elector.release().expect("a release"));
    assert_eq!(readiness.led().0, None, "a lease let go leads none");
    take(&mut elector, 2);
    assert_eq!(readiness.state(), State::Starting);
    assert_eq!(readiness.led().0, Some(2));

    phase.send_replace(Phase::Serving);
    assert_eq!(readiness.state(), State::Leader);
    assert_eq!(readiness.led().0, Some(2));

    phase.send_replace(Phase::Draining);
    assert_eq!(
        elector.fence().leader_term(Instant::now()),
        Some(2),
        "the fence is still open"
    );
    assert_eq!(readiness.led().0, None, "a serve that drains leads none");
}

#[test]
fn a_fence_past_its_deadline_reads_as_a_follower_though_no_step_said_so() {
    let (mut elector, phase, _steps, readiness) = fenced();
    phase.send_replace(Phase::Serving);

    let stale = Instant::now()
        .checked_sub(ElectionSettings::default().renew_deadline + Duration::from_secs(1))
        .expect("an instant three seconds back");
    elector.lead_at(stale);
    assert!(elector.is_holder());
    assert_eq!(readiness.state(), State::Follower);

    assert_eq!(
        elector.tick(Instant::now()).expect("the renewal"),
        TickOutcome::Renewed { term: 1 }
    );
    assert_eq!(readiness.state(), State::Leader);
}

async fn within(reader: &mut Readiness, wanted: State) -> Option<State> {
    tokio::time::timeout(Duration::from_secs(10), reader.wait_for(wanted))
        .await
        .expect("the wait ends within ten seconds")
}

#[tokio::test]
async fn a_reader_sees_the_transitions_and_the_writer_leaving() {
    let (mut elector, phase, steps, mut reader) = fenced();
    assert_eq!(
        within(&mut reader, State::Starting).await,
        Some(State::Starting)
    );

    phase.send_replace(Phase::Serving);
    assert_eq!(
        within(&mut reader, State::Follower).await,
        Some(State::Follower)
    );

    let mut waiter = reader.clone();
    let (waited, ()) = tokio::join!(within(&mut waiter, State::Leader), async {
        tokio::task::yield_now().await;
        elector.lead_at(Instant::now());
        steps.send_replace(ElectionObservation::default());
    });
    assert_eq!(waited, Some(State::Leader));
    assert_eq!(reader.clone().state(), State::Leader);

    drop(steps);
    let mut waiter = reader.clone();
    let (waited, ()) = tokio::join!(within(&mut waiter, State::Draining), async {
        tokio::task::yield_now().await;
        phase.send_replace(Phase::Draining);
    });
    assert_eq!(waited, Some(State::Draining));

    drop(phase);
    assert_eq!(within(&mut reader, State::Leader).await, None);
}

#[tokio::test]
async fn a_waiter_is_woken_where_the_fences_window_ends_with_no_step() {
    let (mut elector, phase, _steps, mut reader, writer) = fenced_written();
    phase.send_replace(Phase::Serving);
    writer.follow();
    let now = Instant::now();
    let ends = now + Duration::from_millis(100);
    let taken = ends
        .checked_sub(ElectionSettings::default().renew_deadline)
        .expect("an instant a renew deadline back");
    elector.lead_at(taken);
    let (sample, turn) = reader.sample_at(now);
    assert_eq!((sample.state, turn), (State::Leader, Some(ends)));
    assert_eq!(
        within(&mut reader, State::Syncing).await,
        Some(State::Syncing)
    );
}

#[test]
fn a_sample_carries_the_takeovers_the_election_loop_counted() {
    let (_elector, _phase, steps, reader, _writer) = fenced_written();
    steps.send_replace(ElectionObservation {
        takeovers: [2, 1],
        ..ElectionObservation::default()
    });
    let (sample, _) = reader.sample_at(Instant::now());
    assert_eq!(sample.takeovers, [2, 1]);
}

fn a_release_under_two_readers() -> bool {
    const HELD: Duration = Duration::from_millis(50);
    let (mut elector, phase, _steps, readiness) = fenced();
    phase.send_replace(Phase::Serving);
    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    let ends = elector.fence().turns_at(taken);
    assert!(ends.is_some(), "an open fence names its window's end");
    let (ran, runs) = mpsc::channel();
    let mut readers = None;
    // No reader passes its read of the phase, which stands behind its read
    // of the fence, until the lease is let go.
    phase.send_modify(|_| {
        let sample = thread::spawn({
            let (ran, reader) = (ran.clone(), readiness.clone());
            move || {
                ran.send(()).expect("the case waits for the word");
                reader.sample_at(taken)
            }
        });
        let led = thread::spawn({
            let reader = readiness.clone();
            move || {
                ran.send(()).expect("the case waits for the word");
                reader.led()
            }
        });
        for _ in 0..2 {
            runs.recv().expect("a reader runs");
        }
        thread::sleep(HELD);
        assert!(elector.release().expect("the release"));
        readers = Some((sample, led));
    });
    let (sample, led) = readers.expect("two readers");
    let sampled = sample.join().expect("the sample is read");
    let led = led.join().expect("the lead is read");
    let sampled = (sampled.0.state, sampled.1);
    let whole = [(State::Leader, ends), (State::Follower, None)];
    assert!(whole.contains(&sampled), "{sampled:?}");
    assert!([(Some(1), ends), (None, None)].contains(&led), "{led:?}");
    sampled.0 == State::Leader || led.0.is_some()
}

#[test]
fn a_reader_held_while_the_lease_is_released_reads_its_fence_once() {
    const RUNS: usize = 20;
    let found = (0..RUNS).any(|_| a_release_under_two_readers());
    assert!(
        found,
        "no release of {RUNS} found a reader in its sample: a reader must read its fence ahead of its phase"
    );
}

#[test]
fn a_follower_that_runs_a_standby_is_ready_only_while_it_is_synced() {
    let (mut elector, phase, _steps, readiness, writer) = fenced_written();
    phase.send_replace(Phase::Serving);
    let lag = &readiness.lag;
    let read = |at| readiness.sample_at(at).0;
    let sample = |state, lag, synced| Sample {
        state,
        leads: state == State::Leader,
        lag,
        synced,
        restores: 0,
        takeovers: [0; 2],
    };

    let start = Instant::now();
    assert_eq!(read(start), sample(State::Follower, None, false));

    writer.follow();
    assert_eq!(read(start), sample(State::Syncing, None, false));

    writer.applied(start);
    // The lag holds the frame's instant at a whole microsecond.
    let frame = start - lag.age(start).expect("a frame applied");
    let under = BOUND - Duration::from_micros(1);
    assert_eq!(
        read(frame + under),
        sample(State::Follower, Some(under), true)
    );
    assert_eq!(
        read(frame + BOUND),
        sample(State::Syncing, Some(BOUND), false)
    );

    assert_eq!(readiness.sample_at(frame + under).1, Some(frame + BOUND));
    assert_eq!(readiness.sample_at(frame + BOUND).1, None);

    writer.applied(frame + BOUND);
    assert_eq!(
        read(frame + BOUND),
        sample(State::Follower, Some(Duration::ZERO), true)
    );

    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(read(taken), sample(State::Leader, None, false));

    let ends = taken + ElectionSettings::default().renew_deadline;
    assert_eq!(readiness.sample_at(taken).1, Some(ends));
    assert_eq!(read(ends), sample(State::Leader, None, false));
    let past = ends + Duration::from_nanos(1);
    assert_eq!(
        read(past),
        sample(State::Follower, Some(Duration::ZERO), true)
    );
    assert_eq!(readiness.sample_at(past).1, Some(frame + BOUND + BOUND));

    phase.send_replace(Phase::Draining);
    assert_eq!(readiness.state(), State::Draining);
}

#[test]
fn a_standby_under_a_bound_its_clock_cannot_add_stays_ready_with_no_lapse_to_wake_at() {
    let mut elector = Elector::alone("controller-0@127.0.0.1:1", ElectionSettings::default())
        .expect("the default settings are in order");
    // The bound is the longest interval a host states: no clock holds a frame's instant plus it.
    let (writer, lag) = Lag::new(Duration::from_secs(u64::MAX));
    writer.of_one_take();
    writer.follow();
    let (_standing, stepped) = watch::channel(ElectionObservation::default());
    let (phase, readiness) = detached(elector.fence(), stepped, Arc::clone(&lag));
    phase.send_replace(Phase::Serving);
    let start = Instant::now();
    assert_eq!(readiness.sample_at(start).0, Sample::from(State::Syncing));

    writer.applied(start);
    assert_eq!(readiness.sample_at(start).0.state, State::Follower);
    let frame = start - lag.age(start).expect("a frame applied");
    let day = Duration::from_secs(86_400);
    for behind in [day, 60 * day] {
        let ready = Sample {
            state: State::Follower,
            leads: false,
            lag: Some(behind),
            synced: true,
            restores: 0,
            takeovers: [0; 2],
        };
        assert_eq!(readiness.sample_at(frame + behind), (ready, None));
    }

    let taken = Instant::now();
    assert_eq!(
        elector.tick(taken).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    assert_eq!(readiness.sample_at(taken).0, Sample::from(State::Leader));
}

#[tokio::test]
async fn a_waiter_looks_again_when_a_frame_ends_a_silence_and_when_the_sync_lapses() {
    let (elector, phase, _steps, mut reader, writer) = fenced_written();
    phase.send_replace(Phase::Serving);
    writer.follow();
    assert_eq!(
        within(&mut reader, State::Syncing).await,
        Some(State::Syncing)
    );
    let mut waiter = reader.clone();
    let (waited, ()) = tokio::join!(within(&mut waiter, State::Follower), async {
        tokio::task::yield_now().await;
        writer.applied(Instant::now());
    });
    assert_eq!(waited, Some(State::Follower));

    let (writer, short) = Lag::new(Duration::from_millis(300));
    writer.of_one_take();
    writer.follow();
    let (_standing, stepped) = watch::channel(ElectionObservation::default());
    let (phase, mut reader) = detached(elector.fence(), stepped, Arc::clone(&short));
    phase.send_replace(Phase::Serving);
    writer.applied(Instant::now());
    assert_eq!(
        within(&mut reader, State::Syncing).await,
        Some(State::Syncing)
    );
}

#[tokio::test(start_paused = true)]
async fn a_waiter_wakes_at_the_lapse_it_read_and_no_later() {
    // A timer is a millisecond coarse.
    const COARSE: Duration = Duration::from_millis(2);
    let (_elector, _phase, _steps, mut reader) = fenced();
    // The paused clock steps to the next timer: its reading at the
    // wake is the instant the waiter slept to.
    let start = tokio::time::Instant::now();
    let held = Duration::from_millis(300);
    let lapse = start.into_std() + held;
    let woke = tokio::time::timeout(HOUR, reader.moved_by(Some(lapse))).await;
    assert!(matches!(woke, Ok(Some(()))), "{woke:?}");
    let late = start.elapsed().checked_sub(held);
    assert!(late.is_some_and(|late| late < COARSE), "{late:?}");

    let past = tokio::time::Instant::now();
    let woke = tokio::time::timeout(HOUR, reader.moved_by(Some(lapse))).await;
    assert!(matches!(woke, Ok(Some(()))), "{woke:?}");
    assert!(past.elapsed() < COARSE, "{:?}", past.elapsed());

    let woke = tokio::time::timeout(HOUR, reader.moved_by(None)).await;
    assert!(woke.is_err(), "{woke:?}");
}

#[test]
fn a_timer_holds_a_turn_only_where_the_clock_holds_a_millisecond_past_it() {
    let last = last_instant();
    let held = last - Duration::from_millis(1);
    assert_eq!(timed(Some(held)), Some(held));
    assert_eq!(timed(Some(held + Duration::from_nanos(1))), None);
    assert_eq!(timed(Some(last)), None);
    let now = Instant::now();
    assert_eq!(timed(Some(now)), Some(now));
    assert_eq!(timed(None), None);
}

#[tokio::test(start_paused = true)]
async fn a_waiter_sleeps_on_where_the_clock_holds_no_millisecond_past_its_turn() {
    let (_elector, _phase, _steps, mut reader) = fenced();
    let last = last_instant();
    // A timer rounds its deadline up to the next millisecond, and the clock holds none past a turn
    // in its last one, so the waiter sleeps on as with no turn.
    for under in [0, 1, 999_998, 1_000_000].map(Duration::from_nanos) {
        let turn = last - under;
        let woke = tokio::time::timeout(HOUR, reader.moved_by(Some(turn))).await;
        assert!(woke.is_err(), "{under:?}: {woke:?}");
    }
}

#[test]
fn a_sample_tells_the_restores_the_standby_asked_whatever_the_state() {
    let (mut elector, phase, _steps, readiness, writer) = fenced_written();
    phase.send_replace(Phase::Serving);
    writer.follow();
    let asked = |at| readiness.sample_at(at).0.restores;
    assert_eq!(asked(Instant::now()), 0);
    writer.asked();
    writer.asked();
    assert_eq!(asked(Instant::now()), 2);
    assert_eq!(
        elector.tick(Instant::now()).expect("the take"),
        TickOutcome::Acquired { term: 1 }
    );
    let sample = readiness.sample_at(Instant::now()).0;
    assert_eq!((sample.state, sample.restores), (State::Leader, 2));
}

#[test]
fn a_handle_reads_the_logs_head_and_the_writes_behind_a_mark() {
    let log = Arc::new(Log::new(2));
    let (_elector, _phase, _steps, handle) = fenced();
    let readiness = Readiness {
        log: Arc::clone(&log),
        ..handle
    };
    let write = |epoch| {
        let change = MembershipChange::Relabelled {
            id: WorkerId(epoch),
        };
        assert!(log.member(None, None, epoch, change, None, None));
    };
    write(1);
    let mark = readiness.log_head();
    assert_eq!(mark, log.head());
    write(2);
    write(3);
    let mut out = Vec::new();
    assert_eq!(readiness.log_after(mark, Log::BATCH, &mut out), Ok(()));
    let epochs = out.iter().filter_map(|entry| match entry.event {
        Event::Member { epoch, .. } | Event::Status { epoch, .. } => Some(epoch),
        Event::Term | Event::Generation { .. } | Event::RateLimits { .. } => None,
    });
    assert_eq!(epochs.collect::<Vec<_>>(), [2, 3]);
    assert_eq!(out.last().map(|entry| entry.at), Some(readiness.log_head()));
    assert_eq!(readiness.log_after(mark, 1, &mut out), Ok(()));
    assert_eq!(out.len(), 1);
    write(4);
    assert_eq!(readiness.log_after(mark, 1, &mut out), Err(LogPositionLost));
}
