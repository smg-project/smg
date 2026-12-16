use std::{
    borrow::Cow,
    cell::{Cell, RefCell},
    future::Future,
    path::PathBuf,
    pin::Pin,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

use tokio::{
    sync::{mpsc, watch},
    task::JoinSet,
};

use super::{
    number, observe, run_commands, Command, Ended, Fault, Lane, LaneEvents, LaneState, ObserveLane,
    Opened, Peer, Requests, Runtime, Said, SendError, Spoken, Stand, Turn, Wait, Witness,
    OBSERVE_WINDOW, PEER_TEXT, PROMISE_MICROS, RECONNECT_PAUSE, STAND, WINDOW,
};
use crate::{
    plugins::{grpc::config::Transport, shared::OpenDecisions},
    service::proto,
    tracking::lease,
};

#[derive(Default)]
struct Counted {
    late: AtomicU64,
}

impl LaneEvents for Counted {
    fn connected(&self) {}
    fn stream_failed(&self, _why: &str, _at: Instant) {}
    fn late_answer(&self) {
        self.late.fetch_add(1, Ordering::Relaxed);
    }
    fn observe_failed(&self, _why: &str) {}
}

/// A peer nothing listens behind, none of its streams settled.
fn nowhere() -> Arc<Peer> {
    peer(Spoken::default())
}

/// A plugin's version as one settled `Decide` stream fixed it.
fn standing_on(version: u32) -> Spoken {
    Spoken {
        stand: watch::Sender::new(Stand {
            fixed: version,
            standing: 1,
            settles: 1,
        }),
    }
}

fn peer(spoken: Spoken) -> Arc<Peer> {
    Arc::new(Peer {
        name: "p".to_owned(),
        transport: Transport::Unix {
            path: PathBuf::from("/nonexistent/p.sock"),
            peer_uid: None,
        },
        config: Vec::new(),
        exposure: proto::Exposure::default(),
        counters: Vec::new(),
        connect: Duration::from_secs(1),
        answer_bytes: super::answer_bytes(128, 0),
        versions: 1..=2,
        spoken,
    })
}

fn cold_lane(events: &Arc<Counted>) -> Lane {
    let peer = nowhere();
    let events: Arc<dyn LaneEvents> = Arc::clone(events) as _;
    let weak: Weak<dyn LaneEvents> = Arc::downgrade(&events);
    Lane::new(peer, weak, Arc::new(Witness::new()))
}

/// An open lane with no stream behind it: the frames stay in `rx`.
fn open_lane(
    events: &Arc<Counted>,
    capacity: usize,
) -> (Lane, mpsc::Receiver<proto::PluginRequest>) {
    let lane = cold_lane(events);
    let (tx, rx) = mpsc::channel(capacity);
    lane.set_ready(tx, 7);
    (lane, rx)
}

fn answer(decision_id: u64) -> proto::PluginDecision {
    proto::PluginDecision {
        decision_id,
        ..proto::PluginDecision::default()
    }
}

fn answered(wait: Wait) -> Option<u64> {
    match wait {
        Wait::Answered(_, decision) => Some(decision.decision_id),
        Wait::Missed | Wait::Broken => None,
    }
}

#[test]
fn two_frames_in_flight_each_find_their_own_answer() {
    let events = Arc::new(Counted::default());
    let (lane, _rx) = open_lane(&events, 16);
    let (first, second) = (lane.next_id(), lane.next_id());
    assert_ne!(first, 0, "a frame's id is never zero");
    lane.send(first, proto::PluginDecide::default())
        .expect("sent");
    lane.send(second, proto::PluginDecide::default())
        .expect("sent");
    lane.deliver(answer(second));
    lane.deliver(answer(first));
    let soon = Instant::now() + Duration::from_secs(5);
    assert_eq!(answered(lane.wait_answer(first, soon)), Some(first));
    assert_eq!(answered(lane.wait_answer(second, soon)), Some(second));
    assert_eq!(events.late.load(Ordering::Relaxed), 0);
}

#[test]
fn a_missed_or_forgotten_frame_frees_its_place_and_its_answer_is_late() {
    let events = Arc::new(Counted::default());
    let (lane, _rx) = open_lane(&events, 16);
    let missed = lane.next_id();
    lane.send(missed, proto::PluginDecide::default())
        .expect("sent");
    assert!(matches!(
        lane.wait_answer(missed, Instant::now()),
        Wait::Missed
    ));
    lane.deliver(answer(missed));
    let forgotten = lane.next_id();
    lane.send(forgotten, proto::PluginDecide::default())
        .expect("sent");
    lane.forget(forgotten);
    lane.deliver(answer(forgotten));
    // An id of zero names no frame, whatever the free places hold.
    lane.deliver(answer(0));
    assert_eq!(events.late.load(Ordering::Relaxed), 3);
}

#[test]
fn a_frame_past_the_window_is_not_sent_and_a_freed_place_is_taken_again() {
    let events = Arc::new(Counted::default());
    let (lane, mut rx) = open_lane(&events, WINDOW * 2);
    let ids: Vec<u64> = (0..WINDOW).map(|_| lane.next_id()).collect();
    for &id in &ids {
        lane.send(id, proto::PluginDecide::default()).expect("sent");
    }
    let over = lane.next_id();
    assert_eq!(
        lane.send(over, proto::PluginDecide::default()).err(),
        Some(SendError::Full)
    );
    lane.deliver(answer(ids[0]));
    let soon = Instant::now() + Duration::from_secs(5);
    assert_eq!(answered(lane.wait_answer(ids[0], soon)), Some(ids[0]));
    lane.send(over, proto::PluginDecide::default())
        .expect("a place is free");
    let mut frames = 0;
    while rx.try_recv().is_ok() {
        frames += 1;
    }
    assert_eq!(
        frames,
        WINDOW + 1,
        "the refused frame never entered the stream"
    );
}

#[test]
fn a_stream_that_goes_breaks_every_frame_in_flight_and_refuses_the_next() {
    let events = Arc::new(Counted::default());
    let (lane, _rx) = open_lane(&events, 16);
    let (first, second) = (lane.next_id(), lane.next_id());
    lane.send(first, proto::PluginDecide::default())
        .expect("sent");
    lane.send(second, proto::PluginDecide::default())
        .expect("sent");
    lane.fail("the plugin ended the stream".into());
    let soon = Instant::now() + Duration::from_secs(5);
    assert!(matches!(lane.wait_answer(first, soon), Wait::Broken));
    assert!(matches!(lane.wait_answer(second, soon), Wait::Broken));
    assert_eq!(
        lane.send(lane.next_id(), proto::PluginDecide::default())
            .err(),
        Some(SendError::NotReady)
    );
    assert!(lane.stages().is_none());
}

fn at(witness: &Witness, ms: u64) -> Instant {
    witness.origin + Duration::from_millis(ms)
}

#[test]
fn a_thread_not_seen_for_longer_than_its_promise_has_stalled() {
    let promise = Duration::from_micros(PROMISE_MICROS);
    let witness = Witness::new();
    // Idle time before the first flight cannot count as a stall.
    let sent = at(&witness, 10_000);
    witness.took_flight(sent);
    assert!(!witness.stalled_between(sent, sent + promise));
    assert!(
        witness.stalled_between(sent, sent + promise + Duration::from_micros(1)),
        "the gap stands: the thread has not run since"
    );
    // Later timely stamps must preserve the last closed gap.
    let back = sent + promise + Duration::from_millis(6);
    witness.stamp_at(back);
    witness.stamp_at(back + Duration::from_millis(1));
    let later = back + Duration::from_millis(2);
    witness.stamp_at(later);
    assert!(
        witness.stalled_between(sent, later),
        "a frame in flight across it"
    );
    assert!(
        witness.stalled_between(back - Duration::from_micros(1), later),
        "a frame sent a microsecond before it ended"
    );
    assert!(
        !witness.stalled_between(back, later),
        "a frame sent in the microsecond it ended"
    );
    assert!(
        !witness.stalled_between(back + Duration::from_micros(1), later),
        "a frame sent after it"
    );
    assert!(
        !witness.stalled_between(at(&witness, 1), at(&witness, 9_999)),
        "a frame that landed before it"
    );
    // Touching either endpoint of a closed gap alone does not count as crossing it.
    assert!(
        !witness.stalled_between(at(&witness, 1), sent),
        "a frame that landed in the microsecond it began"
    );
    assert!(
        witness.stalled_between(at(&witness, 1), sent + Duration::from_micros(1)),
        "a frame that landed a microsecond into it"
    );
}

#[test]
fn the_first_frame_in_flight_starts_the_promise_and_a_later_one_does_not() {
    let promise = Duration::from_micros(PROMISE_MICROS);
    let witness = Witness::new();
    let first = at(&witness, 1_000);
    witness.took_flight(first);
    let second = first + promise;
    witness.took_flight(second);
    assert!(witness.stalled_between(second, second + Duration::from_micros(1)));
    witness.landed();
    witness.landed();
    let third = at(&witness, 60_000);
    witness.took_flight(third);
    assert!(!witness.stalled_between(third, third + promise));
    witness.stamp_at(third + promise);
    assert!(!witness.stalled_between(third, third + promise));
}

/// No ticker runs here. Retry if scheduling may have delayed the next send past the promise.
#[test]
fn an_arriving_answer_stamps_the_witness_and_keeps_the_gap_before_it() {
    let events = Arc::new(Counted::default());
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        let (lane, _rx) = open_lane(&events, 16);
        let first = lane.next_id();
        let sent = lane
            .send(first, proto::PluginDecide::default())
            .expect("sent");
        std::thread::sleep(Duration::from_micros(PROMISE_MICROS + 2_000));
        let before = Instant::now();
        lane.deliver(answer(first));
        // The first frame still holds its place, so the next send cannot restart the promise.
        let after = lane
            .send(lane.next_id(), proto::PluginDecide::default())
            .expect("sent");
        if after.saturating_duration_since(before) > Duration::from_micros(PROMISE_MICROS) {
            assert!(Instant::now() < until, "the runner held every try");
            continue;
        }
        assert!(
            !lane.stalled_between(after, after),
            "the delivery was a run of the thread"
        );
        let soon = Instant::now() + Duration::from_secs(5);
        let Wait::Answered(arrived, _) = lane.wait_answer(first, soon) else {
            panic!("the first frame was answered");
        };
        assert!(
            lane.stalled_between(sent, arrived),
            "the answer came across a gap past the promise"
        );
        assert!(
            !lane.stalled_between(arrived, arrived),
            "a frame in the gap's closing microsecond"
        );
        assert!(
            lane.stalled_between(arrived - Duration::from_micros(1), arrived),
            "a frame a microsecond before the gap closed"
        );
        assert!(
            !lane.stalled_between(sent, sent),
            "an answer owed until the gap's first microsecond"
        );
        assert!(
            lane.stalled_between(sent, sent + Duration::from_micros(1)),
            "an answer owed a microsecond into the gap"
        );
        break;
    }
}

#[test]
fn the_ticker_stamps_while_a_frame_is_in_flight_and_parks_with_none() {
    let runtime = Runtime::new(&OpenDecisions::new()).expect("a runtime");
    let witness = Arc::clone(&runtime.witness);
    let ran = || witness.ran.load(Ordering::Relaxed);
    let advances = |within: Duration| {
        let (from, until) = (ran(), Instant::now() + within);
        while ran() == from && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        ran() != from
    };
    assert!(
        !advances(Duration::from_millis(30)),
        "no frame in flight: nothing ticks"
    );
    witness.took_flight(Instant::now());
    let sent = ran();
    assert!(
        advances(Duration::from_secs(5)),
        "a frame in flight: a tick"
    );
    assert!(advances(Duration::from_secs(5)), "and the next");
    assert!(ran() > sent);
    witness.landed();
    // The tick in flight when the frame landed may still stamp.
    std::thread::sleep(Duration::from_millis(10));
    assert!(
        !advances(Duration::from_millis(30)),
        "the frame landed: the ticker parks"
    );
}

#[test]
fn a_runtimes_lane_counts_its_frames_on_that_runtimes_witness() {
    let (maker, other) = (
        Runtime::new(&OpenDecisions::new()).expect("a runtime"),
        Runtime::new(&OpenDecisions::new()).expect("another runtime"),
    );
    let events = Arc::new(Counted::default());
    let listener: Arc<dyn LaneEvents> = Arc::clone(&events) as _;
    let lane = maker.lane(nowhere(), Arc::downgrade(&listener));
    assert!(Arc::ptr_eq(&lane.witness, &maker.witness));
    assert!(lane.is_of(&maker));
    assert!(!lane.is_of(&other));
}

/// Use the lane's own runtime so its I/O thread stamps the witness counting those flights.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the runtime that made it")]
fn a_lane_asked_through_another_runtime_than_its_maker_stops_a_debug_build() {
    let (maker, other) = (
        Runtime::new(&OpenDecisions::new()).expect("a runtime"),
        Runtime::new(&OpenDecisions::new()).expect("another runtime"),
    );
    let events = Arc::new(Counted::default());
    let listener: Arc<dyn LaneEvents> = Arc::clone(&events) as _;
    let lane = Arc::new(maker.lane(nowhere(), Arc::downgrade(&listener)));
    lane.connect(&other);
}

#[test]
fn a_lane_counts_its_frames_in_flight_on_the_witness_until_each_lands() {
    let events = Arc::new(Counted::default());
    let (lane, _rx) = open_lane(&events, 1);
    let flying = || lane.witness.in_flight.load(Ordering::Relaxed);
    let (answered_id, missed, forgotten, refused) = (
        lane.next_id(),
        lane.next_id(),
        lane.next_id(),
        lane.next_id(),
    );
    lane.send(answered_id, proto::PluginDecide::default())
        .expect("sent");
    assert_eq!(flying(), 1);
    assert_eq!(
        lane.send(refused, proto::PluginDecide::default()).err(),
        Some(SendError::Full)
    );
    assert_eq!(flying(), 1);
    lane.deliver(answer(answered_id));
    let soon = Instant::now() + Duration::from_secs(5);
    assert_eq!(
        answered(lane.wait_answer(answered_id, soon)),
        Some(answered_id)
    );
    assert_eq!(flying(), 0, "an answered frame landed");
    let (lane, _rx) = open_lane(&events, 16);
    let flying = || lane.witness.in_flight.load(Ordering::Relaxed);
    lane.send(missed, proto::PluginDecide::default())
        .expect("sent");
    lane.send(forgotten, proto::PluginDecide::default())
        .expect("sent");
    assert_eq!(flying(), 2);
    assert!(matches!(
        lane.wait_answer(missed, Instant::now()),
        Wait::Missed
    ));
    assert_eq!(flying(), 1, "a missed frame landed");
    lane.forget(forgotten);
    lane.forget(forgotten);
    assert_eq!(flying(), 0, "a forgotten frame landed, once");
    lane.forget(0);
    assert_eq!(flying(), 0, "an id of zero names no frame");
    let witness = Arc::clone(&lane.witness);
    lane.send(lane.next_id(), proto::PluginDecide::default())
        .expect("sent");
    assert_eq!(witness.in_flight.load(Ordering::Relaxed), 1);
    drop(lane);
    assert_eq!(witness.in_flight.load(Ordering::Relaxed), 0);
}

/// Reconnecting repeatedly must not leave one task per ended stream in the I/O loop.
#[tokio::test]
async fn an_ended_streams_task_leaves_the_loops_set() {
    let (commands, taken) = mpsc::unbounded_channel();
    let mut looping = JoinSet::new();
    looping.spawn(run_commands(taken, Arc::new(Witness::new())));
    let events = Arc::new(Counted::default());
    let lane = Arc::new(cold_lane(&events));
    assert!(commands.send(Command::Connect(Arc::clone(&lane))).is_ok());
    let mut waits = 0;
    while lane.failure().is_none() {
        waits += 1;
        assert!(waits < 10_000, "the connect to no socket never failed");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    // Give the loop a turn to reap the failed connect.
    for _ in 0..3 {
        tokio::task::yield_now().await;
    }
    drop(commands);
    let streams = looping
        .join_next()
        .await
        .expect("the loop's task")
        .expect("the loop ends with its commands");
    assert_eq!(streams.len(), 1, "the witness's ticker alone is left");
}

#[derive(Default)]
struct Dated {
    failed: parking_lot::Mutex<Vec<Instant>>,
}

impl LaneEvents for Dated {
    fn connected(&self) {}
    fn stream_failed(&self, _why: &str, at: Instant) {
        self.failed.lock().push(at);
    }
    fn late_answer(&self) {}
    fn observe_failed(&self, _why: &str) {}
}

/// The breaker must use the lane's failure time even if the I/O thread reports late.
#[tokio::test]
async fn a_failed_streams_telling_carries_the_instant_its_lane_was_dated_by() {
    let (commands, taken) = mpsc::unbounded_channel();
    let mut looping = JoinSet::new();
    looping.spawn(run_commands(taken, Arc::new(Witness::new())));
    let events = Arc::new(Dated::default());
    let listener: Arc<dyn LaneEvents> = Arc::clone(&events) as _;
    let lane = Arc::new(Lane::new(
        nowhere(),
        Arc::downgrade(&listener),
        Arc::new(Witness::new()),
    ));
    assert!(commands.send(Command::Connect(Arc::clone(&lane))).is_ok());
    let mut waits = 0;
    while events.failed.lock().is_empty() {
        waits += 1;
        assert!(waits < 10_000, "the connect to no socket was never told");
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    let dated = match &*lane.state.lock() {
        LaneState::Failed(_, at) => Some(*at),
        _ => None,
    };
    assert_eq!(
        events.failed.lock().first().copied(),
        dated,
        "the telling carries the lane's own instant"
    );
}

/// Records each `Observe` failure before panicking on the first `panics` notifications.
struct Told {
    panics: usize,
    told: parking_lot::Mutex<Vec<(tokio::time::Instant, String)>>,
}

impl LaneEvents for Told {
    fn connected(&self) {}
    fn stream_failed(&self, _why: &str, _at: Instant) {}
    fn late_answer(&self) {}
    fn observe_failed(&self, why: &str) {
        let tellings = {
            let mut told = self.told.lock();
            told.push((tokio::time::Instant::now(), why.to_owned()));
            told.len()
        };
        assert!(tellings > self.panics, "telling {tellings} panics");
    }
}

/// A `Decide` stream stands on version 1 so `Observe` can open.
fn told(panics: usize) -> (Arc<Told>, ObserveLane, mpsc::Sender<proto::ObserveRequest>) {
    let events = Arc::new(Told {
        panics,
        told: parking_lot::Mutex::new(Vec::new()),
    });
    let listener: Arc<dyn LaneEvents> = Arc::clone(&events) as _;
    let (raise, raised) = mpsc::channel(4);
    let lane = ObserveLane::new(peer(standing_on(1)), Arc::downgrade(&listener), raised);
    (events, lane, raise)
}

#[derive(Clone, Default)]
struct Errors(Arc<AtomicU64>);

impl tracing::Subscriber for Errors {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::ERROR
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// Log once per outage and once per panic streak. A call that stood resets both when it ends.
#[test]
fn the_end_of_a_call_that_stood_arms_both_lines() {
    let mut said = Said::default();
    assert!(said.ended(false), "an outage's first failure");
    assert!(!said.ended(false));
    assert!(said.panicked(), "a streak's first panic");
    assert!(!said.panicked());
    assert!(!said.ended(false), "a panicked turn arms nothing");
    assert!(said.ended(true), "the end of a call that stood");
    assert!(said.panicked(), "the streak is armed with the outage");
    assert!(!said.ended(false));
    assert!(!said.panicked());
}

enum Step {
    Refused,
    Panics,
    /// A call opens and ends by its outcome this long after.
    Ends(Duration),
    /// After this delay the receiver drops as an event is raised. The call gives no outcome.
    Goes(Duration),
}

type Scripted = Pin<Box<dyn Future<Output = Result<(), tonic::Status>>>>;

/// Records open attempts on the loop clock and event numbers received.
#[derive(Default)]
struct Ran {
    opens: RefCell<Vec<tokio::time::Instant>>,
    taken: Rc<RefCell<Vec<u64>>>,
}

/// After the scripted steps, the next open stays pending until the one-hour timeout.
async fn scripted(
    lane: &ObserveLane,
    raise: &mpsc::Sender<proto::ObserveRequest>,
    steps: Vec<Step>,
) -> Ran {
    let ran = Ran::default();
    let mut steps = steps.into_iter();
    let open = |_version: u32| {
        ran.opens.borrow_mut().push(tokio::time::Instant::now());
        let (step, raise, taken) = (steps.next(), raise.clone(), Rc::clone(&ran.taken));
        async move {
            let (tx, mut rx) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
            let (after, goes) = match step {
                None => return std::future::pending().await,
                Some(Step::Refused) => return Err(Cow::Borrowed("refused")),
                Some(Step::Panics) => panic!("the opener panics"),
                Some(Step::Ends(after)) => (after, false),
                Some(Step::Goes(after)) => (after, true),
            };
            let call: Scripted = Box::pin(async move {
                let end = tokio::time::sleep(after);
                tokio::pin!(end);
                loop {
                    tokio::select! {
                        () = &mut end => break,
                        Some(sent) = rx.recv() => {
                            if let Some(proto::observe_request::Request::Event(event)) =
                                sent.request
                            {
                                taken.borrow_mut().push(event.seq);
                            }
                        }
                    }
                }
                if goes {
                    drop(rx);
                    raise.try_send(raised()).expect("the queue takes an event");
                    return std::future::pending().await;
                }
                Err(tonic::Status::unavailable("the plugin went"))
            });
            Ok::<Opened<Scripted>, Cow<'static, str>>((call, tx))
        }
    };
    let _ = tokio::time::timeout(Duration::from_secs(3_600), observe(lane, open)).await;
    ran
}

/// `Observe` waits for the first `Decide` settle and can outlive the last stream.
#[tokio::test(start_paused = true)]
async fn an_observe_call_names_the_version_its_plugins_decide_streams_fixed() {
    // On a version change, wait up to one frame for the old answer with no failure or retry pause.
    let events = Arc::new(Told {
        panics: 0,
        told: parking_lot::Mutex::new(Vec::new()),
    });
    let listener: Arc<dyn LaneEvents> = Arc::clone(&events) as _;
    let (_raise, raised) = mpsc::channel(4);
    let lane = ObserveLane::new(nowhere(), Arc::downgrade(&listener), raised);
    let (named, answered) = (RefCell::new(Vec::new()), Rc::new(Cell::new(0)));
    let open = |version: u32| {
        named
            .borrow_mut()
            .push((tokio::time::Instant::now(), version));
        let answered = Rc::clone(&answered);
        async move {
            let (tx, mut rx) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
            let call: Scripted = Box::pin(async move {
                while rx.recv().await.is_some() {}
                answered.set(answered.get() + 1);
                Ok::<(), tonic::Status>(())
            });
            Ok::<Opened<Scripted>, Cow<'static, str>>((call, tx))
        }
    };
    let (spoken, minute) = (&lane.peer.spoken, Duration::from_secs(60));
    let settles = async {
        tokio::time::sleep(minute).await;
        assert!(named.borrow().is_empty(), "no stream has settled");
        let first = spoken.settle(1).expect("the first settle");
        tokio::time::sleep(minute).await;
        drop(first);
        tokio::time::sleep(minute).await;
        let _second = spoken.settle(2).expect("the next settle fixes it anew");
        tokio::time::sleep(minute).await;
    };
    let start = tokio::time::Instant::now();
    tokio::select! {
        () = observe(&lane, open) => panic!("the plugin is loaded"),
        () = settles => {}
    }
    assert_eq!(
        named.into_inner(),
        [(start + minute, 1), (start + minute * 3, 2)],
        "one call a version, each opened as its settle fell"
    );
    assert!(events.told.lock().is_empty(), "no call failed");
    assert_eq!(answered.get(), 1, "the ended call's answer was awaited");
}

/// Protocol version, event number, whether the word is `Left`, and receipt time.
type Heard = (u32, u64, bool, tokio::time::Instant);

fn unsettled() -> (Arc<Told>, ObserveLane, mpsc::Sender<proto::ObserveRequest>) {
    let events = Arc::new(Told {
        panics: 0,
        told: parking_lot::Mutex::new(Vec::new()),
    });
    let listener: Arc<dyn LaneEvents> = Arc::clone(&events) as _;
    let (raise, raised) = mpsc::channel(4);
    let lane = ObserveLane::new(nowhere(), Arc::downgrade(&listener), raised);
    (events, lane, raise)
}

/// The call records events until the host closes the request stream.
fn standing_call(
    version: u32,
    heard: Rc<RefCell<Vec<Heard>>>,
) -> impl Future<Output = Result<Opened<Scripted>, Cow<'static, str>>> {
    use crate::plugins::grpc::view;
    let (tx, mut rx) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
    let call: Scripted = Box::pin(async move {
        while let Some(written) = rx.recv().await {
            if let Some(proto::observe_request::Request::Event(event)) = written.request {
                let left = event
                    .event
                    .as_ref()
                    .is_some_and(|word| view::since(word) == 2);
                let now = tokio::time::Instant::now();
                heard.borrow_mut().push((version, event.seq, left, now));
            }
        }
        Ok(())
    });
    std::future::ready(Ok((call, tx)))
}

/// A membership word as the door raises it, behind no refusal.
fn word(change: &lease::Membership<'_>) -> proto::ObserveRequest {
    use crate::plugins::grpc::view;
    proto::ObserveRequest {
        request: Some(proto::observe_request::Request::Event(
            proto::LifecycleEvent {
                seq: 0,
                event: Some(view::membership(change)),
            },
        )),
    }
}

/// A ready version change takes priority even over a relabelling that both versions support.
#[tokio::test(start_paused = true)]
async fn a_word_raised_behind_a_move_is_written_by_the_call_that_names_it() {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let (models, minute) = (["m".to_owned()], Duration::from_secs(60));
    for round in 0..32 {
        let is_left = round % 2 == 0;
        let (events, lane, raise) = unsettled();
        let heard = Rc::new(RefCell::new(Vec::new()));
        let open = |version| standing_call(version, Rc::clone(&heard));
        let spoken = &lane.peer.spoken;
        let settles = async {
            let first = spoken.settle(1).expect("the first settle");
            tokio::time::sleep(minute).await;
            drop(first);
            let _second = spoken.settle(2).expect("the next settle fixes it anew");
            let raised = if is_left {
                Membership::Left {
                    id: WorkerId(7),
                    models: &models,
                }
            } else {
                Membership::Relabelled(WorkerId(7))
            };
            raise.try_send(word(&raised)).expect("the queue takes it");
            tokio::time::sleep(minute).await;
        };
        tokio::select! {
            () = observe(&lane, open) => panic!("the plugin is loaded"),
            () = settles => {}
        }
        let heard: Vec<_> = heard
            .borrow()
            .iter()
            .map(|&(version, seq, left, _)| (version, seq, left))
            .collect();
        assert_eq!(heard, [(2, 1, is_left)], "the call on 2 writes the word");
        assert!(events.told.lock().is_empty(), "no call failed");
    }
}

/// With no `Decide` stream left and version 1 fixed, the events task holds `Left` and later events.
/// Settle midway through a wait frame to distinguish a settle wakeup from a timeout.
/// Even if the stream ends before the task runs, the new call uses the settled version.
/// Version 2 sends both in order. Version 1 drops `Left` unnumbered and sends the relabelling.
async fn a_stream_settles_behind_a_left_word(
    next: u32,
    stands: bool,
) -> (tokio::time::Instant, Vec<Heard>) {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let (models, minute) = (["m".to_owned()], Duration::from_secs(60));
    let (events, lane, raise) = unsettled();
    let heard = Rc::new(RefCell::new(Vec::new()));
    let open = |version| standing_call(version, Rc::clone(&heard));
    let (spoken, settled) = (&lane.peer.spoken, Cell::new(None));
    let settles = async {
        let first = spoken.settle(1).expect("the first settle");
        tokio::time::sleep(minute).await;
        drop(first);
        tokio::time::sleep(minute).await;
        let left = Membership::Left {
            id: WorkerId(7),
            models: &models,
        };
        let relabelled = Membership::Relabelled(WorkerId(7));
        raise.try_send(word(&left)).expect("the queue takes it");
        raise
            .try_send(word(&relabelled))
            .expect("the queue takes it");
        tokio::time::sleep(lane.peer.connect * 3 / 2).await;
        let settle = spoken.settle(next).expect("the next settle");
        let _next = stands.then_some(settle);
        settled.set(Some(tokio::time::Instant::now()));
        tokio::time::sleep(minute).await;
    };
    tokio::select! {
        () = observe(&lane, open) => panic!("the plugin is loaded"),
        () = settles => {}
    }
    assert!(events.told.lock().is_empty(), "no call failed");
    let heard = heard.borrow().clone();
    (settled.get().expect("the settle fell"), heard)
}

#[tokio::test(start_paused = true)]
async fn a_left_word_raised_with_no_stream_standing_is_written_once_one_settles_on_2() {
    let (settled, heard) = a_stream_settles_behind_a_left_word(2, true).await;
    assert_eq!(heard, [(2, 1, true, settled), (2, 2, false, settled)]);
}

#[tokio::test(start_paused = true)]
async fn a_left_word_raised_with_no_stream_standing_is_let_go_once_one_settles_on_1() {
    let (settled, heard) = a_stream_settles_behind_a_left_word(1, true).await;
    assert_eq!(heard, [(1, 1, false, settled)]);
}

#[tokio::test(start_paused = true)]
async fn a_kept_left_word_is_let_go_by_a_settle_on_1_whose_stream_has_ended() {
    let (settled, heard) = a_stream_settles_behind_a_left_word(1, false).await;
    assert_eq!(heard, [(1, 1, false, settled)]);
}

#[tokio::test(start_paused = true)]
async fn a_kept_left_word_is_written_behind_a_settle_on_2_whose_stream_has_ended() {
    let (settled, heard) = a_stream_settles_behind_a_left_word(2, false).await;
    assert_eq!(heard, [(2, 1, true, settled), (2, 2, false, settled)]);
}

/// A version change resets an existing outage only if the outgoing call lasted at least `STAND`.
#[tokio::test(start_paused = true)]
async fn a_call_that_stood_and_was_ended_for_a_move_arms_the_outage_line() {
    let short = STAND - Duration::from_millis(1);
    for (stand, lines) in [(short, 1), (STAND, 2)] {
        let (events, lane, _raise) = unsettled();
        let opens = Cell::new(0);
        let open = |_version: u32| {
            opens.set(opens.get() + 1);
            let stands = opens.get() == 2;
            async move {
                let (tx, mut rx) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
                let call: Scripted = Box::pin(async move {
                    if stands {
                        while rx.recv().await.is_some() {}
                        return Ok(());
                    }
                    Err(tonic::Status::unavailable("the plugin went"))
                });
                Ok::<Opened<Scripted>, Cow<'static, str>>((call, tx))
            }
        };
        let (spoken, frame) = (&lane.peer.spoken, lane.peer.connect);
        let settles = async {
            let first = spoken.settle(1).expect("the first settle");
            // The second call opens a frame behind the first one's end.
            tokio::time::sleep(frame + stand).await;
            drop(first);
            let _second = spoken.settle(2).expect("the next settle fixes it anew");
            tokio::time::sleep(frame / 2).await;
        };
        tokio::select! {
            () = observe(&lane, open) => panic!("the plugin is loaded"),
            () = settles => {}
        }
        assert_eq!(opens.get(), 3, "one failed, one stood, one failed");
        let told = events.told.lock();
        assert_eq!(told.len(), lines, "a stand of {stand:?}: {told:?}");
    }
}

/// Even before the move signal, keep `Left` unnumbered if only the new version can carry it.
#[tokio::test(start_paused = true)]
async fn a_word_taken_ahead_of_the_moves_signal_is_kept_for_the_call_that_carries_it() {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let (models, hour) = (["m".to_owned()], Duration::from_secs(3_600));
    let left = Membership::Left {
        id: WorkerId(7),
        models: &models,
    };
    let (raise, mut queue) = mpsc::channel(4);
    raise.try_send(word(&left)).expect("the queue takes it");
    let (spoken, mut kept) = (standing_on(2), None);
    let (mut sent, mut lost) = (0, 0);
    let heard = Rc::new(RefCell::new(Vec::new()));
    for version in [1, 2] {
        let (call, tx) = standing_call(version, Rc::clone(&heard))
            .await
            .expect("a call opens");
        let requests = Requests {
            tx,
            version,
            spoken: &spoken,
            kept: &mut kept,
        };
        let (queue, never) = (&mut queue, std::future::pending());
        let turn = super::forward(call, requests, queue, &mut sent, &mut lost, hour, never);
        match (version, tokio::time::timeout(hour, turn).await) {
            (1, Ok(Turn::Moved { stood: false })) => {
                assert!(kept.is_some(), "the word is kept");
                assert_eq!((sent, lost), (0, 0), "and took no number");
            }
            (2, Err(_)) => assert!(kept.is_none(), "the word is written"),
            _ => panic!("the call on {version} ended another way"),
        }
    }
    let heard: Vec<_> = heard
        .borrow()
        .iter()
        .map(|&(version, seq, left, _)| (version, seq, left))
        .collect();
    assert_eq!(heard, [(2, 1, true)], "the call on 2 writes the word");
    assert_eq!((sent, lost), (1, 0));
}

/// An event waiting for room takes no number until written, even across a version change.
#[tokio::test(start_paused = true)]
async fn an_event_that_finds_its_call_full_is_written_by_the_next_call() {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let (events, lane, raise) = unsettled();
    let heard = Rc::new(RefCell::new(Vec::new()));
    let open = |version| {
        let heard = Rc::clone(&heard);
        async move {
            if version == 2 {
                return standing_call(version, heard).await;
            }
            // The call on 1 stands and reads nothing: its window fills.
            let (tx, unread) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
            let call: Scripted = Box::pin(async move {
                let _unread = unread;
                std::future::pending().await
            });
            Ok((call, tx))
        }
    };
    let (spoken, minute) = (&lane.peer.spoken, Duration::from_secs(60));
    let relabelled = Membership::Relabelled(WorkerId(7));
    let settles = async {
        let first = spoken.settle(1).expect("the first settle");
        for _ in 0..OBSERVE_WINDOW + 2 {
            let raised = raise.send(word(&relabelled)).await;
            raised.expect("the queue takes it");
        }
        tokio::time::sleep(minute).await;
        drop(first);
        let _second = spoken.settle(2).expect("the next settle fixes it anew");
        tokio::time::sleep(minute).await;
    };
    tokio::select! {
        () = observe(&lane, open) => panic!("the plugin is loaded"),
        () = settles => {}
    }
    assert!(events.told.lock().is_empty(), "no call failed");
    let window = u64::try_from(OBSERVE_WINDOW).expect("a small window");
    let numbers: Vec<_> = heard
        .borrow()
        .iter()
        .map(|&(version, seq, ..)| (version, seq))
        .collect();
    assert_eq!(numbers, [(2, window + 1), (2, window + 2)]);
}

/// No further settle is needed if the version already fixed when the word was kept carries it.
#[tokio::test(start_paused = true)]
async fn a_word_kept_under_a_version_that_carries_it_is_written_with_no_stream_standing() {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let models = ["m".to_owned()];
    let left = Membership::Left {
        id: WorkerId(7),
        models: &models,
    };
    let (events, lane, _raise) = unsettled();
    let mut queue = lane.queue.lock().take().expect("the lane's queue");
    drop(lane.peer.spoken.settle(2).expect("the settle"));
    let mut kept = Some(super::Kept {
        word: word(&left),
        settles: 1,
    });
    let heard = Rc::new(RefCell::new(Vec::new()));
    let mut open = |version| standing_call(version, Rc::clone(&heard));
    let (mut sent, mut lost, mut said) = (0, 0, Said::default());
    let task = super::observe_streams(
        &lane, &mut queue, &mut kept, &mut sent, &mut lost, &mut said, &mut open,
    );
    let stood = tokio::time::timeout(Duration::from_secs(60), task).await;
    assert!(stood.is_err(), "the call on 2 stands");
    let heard: Vec<_> = heard
        .borrow()
        .iter()
        .map(|&(version, seq, left, _)| (version, seq, left))
        .collect();
    assert_eq!(heard, [(2, 1, true)], "the call on 2 writes the kept word");
    assert!(events.told.lock().is_empty(), "no call failed");
}

/// One turn with a standing version 1 stream and no version change. `None` means plugin drop.
async fn forward<C, T>(
    call: C,
    tx: mpsc::Sender<proto::ObserveRequest>,
    queue: &mut mpsc::Receiver<proto::ObserveRequest>,
    sent: &mut u64,
    lost: &mut u64,
    frame: Duration,
) -> Option<Ended>
where
    C: Future<Output = Result<T, tonic::Status>>,
{
    let (spoken, mut kept) = (standing_on(1), None);
    let requests = Requests {
        tx,
        version: 1,
        spoken: &spoken,
        kept: &mut kept,
    };
    let never = std::future::pending();
    match super::forward(call, requests, queue, sent, lost, frame, never).await {
        Turn::Ended(ended) => Some(ended),
        Turn::Dropped | Turn::Moved { .. } => None,
    }
}

/// While a stream stands, both the hello and the error for a conflicting ack name its version.
#[test]
fn the_first_settle_fixes_a_plugins_version_until_its_last_stream_ends() {
    let (spoken, host) = (Spoken::default(), 1..=2);
    assert_eq!(spoken.offer(&host), (1, 2), "no stream stands");
    assert!(!spoken.stands_under(2), "none stands: the write decides");
    let first = spoken.settle(2).expect("the first settle fixes it");
    assert_eq!(spoken.offer(&host), (2, 2), "one stands: its version alone");
    assert!(!spoken.stands_under(2), "a stream on 2 hears a word of 2");
    let second = spoken.settle(2).expect("a second stream joins it");
    assert_eq!(spoken.settle(1).err(), Some(2), "an ack names another");
    drop(first);
    assert_eq!(spoken.offer(&host), (2, 2), "one stands yet");
    drop(second);
    assert_eq!(spoken.offer(&host), (1, 2), "the last end frees it");
    let _anew = spoken.settle(1).expect("the next settle fixes it anew");
    assert_eq!(spoken.offer(&host), (1, 1));
    assert!(
        spoken.stands_under(2) && !spoken.stands_under(1),
        "a stream on 1 hears no word of 2"
    );
}

fn raised() -> proto::ObserveRequest {
    proto::ObserveRequest {
        request: Some(proto::observe_request::Request::Event(
            proto::LifecycleEvent::default(),
        )),
    }
}

/// If a send sees receiver loss first, date the end then and wait up to one frame for the outcome.
#[tokio::test(start_paused = true)]
async fn a_send_that_sees_a_calls_end_first_says_the_calls_outcome() {
    let (raise, mut queue) = mpsc::channel(4);
    raise.try_send(raised()).expect("the queue takes an event");
    let (tx, mut rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async move {
        assert!(rx.recv().await.is_some(), "the call takes an event");
        drop(rx);
        raise.try_send(raised()).expect("the queue takes an event");
        tokio::time::sleep(Duration::from_millis(1)).await;
        Err::<(), _>(tonic::Status::unavailable("the plugin went"))
    };
    let (mut sent, mut lost) = (0, 0);
    let before = tokio::time::Instant::now();
    let ended = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE)
        .await
        .expect("the plugin is loaded");
    assert!(ended.why.contains("the plugin went"), "{}", ended.why);
    assert_eq!(ended.at, before, "the end is dated where the turn saw it");
    assert!(!ended.stood, "an event carried is no stand");
    assert_eq!(sent, 1, "the second event took no number");
    assert!(queue.try_recv().is_err(), "and left the queue for the keep");
}

#[tokio::test(start_paused = true)]
async fn an_event_taken_as_the_calls_receiver_goes_is_kept_for_the_next_call() {
    let (raise, mut queue) = mpsc::channel(4);
    let (tx, rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async {
        tokio::time::sleep(Duration::from_millis(2)).await;
        Err::<(), _>(tonic::Status::unavailable("the plugin went"))
    };
    let goes = async {
        tokio::time::sleep(Duration::from_millis(1)).await;
        drop(rx);
        raise.try_send(raised()).expect("the queue takes an event");
        std::future::pending::<()>().await;
    };
    let (spoken, mut kept) = (standing_on(1), None);
    let (mut sent, mut lost) = (0, 0);
    let requests = Requests {
        tx,
        version: 1,
        spoken: &spoken,
        kept: &mut kept,
    };
    let (queue, frame, never) = (&mut queue, RECONNECT_PAUSE, std::future::pending());
    let turn = super::forward(call, requests, queue, &mut sent, &mut lost, frame, never);
    let turn = tokio::select! {
        turn = turn => turn,
        () = goes => unreachable!("the receiver's end never ends"),
    };
    assert!(matches!(turn, Turn::Ended(_)), "the call ended");
    assert!(kept.is_some(), "the event is kept");
    assert_eq!(sent, 0, "and took no number");
}

/// Even after receiver loss, a standing version 1 stream rules out keeping `Left` for a settle.
#[tokio::test(start_paused = true)]
async fn a_left_word_taken_as_the_calls_receiver_goes_is_let_go_under_a_stream_on_1() {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let models = ["m".to_owned()];
    let left = Membership::Left {
        id: WorkerId(7),
        models: &models,
    };
    let (raise, mut queue) = mpsc::channel(4);
    let (tx, rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async {
        tokio::time::sleep(Duration::from_millis(2)).await;
        Err::<(), _>(tonic::Status::unavailable("the plugin went"))
    };
    let goes = async {
        tokio::time::sleep(Duration::from_millis(1)).await;
        drop(rx);
        raise.try_send(word(&left)).expect("the queue takes a word");
        std::future::pending::<()>().await;
    };
    let (spoken, mut kept) = (standing_on(1), None);
    let (mut sent, mut lost) = (0, 0);
    let requests = Requests {
        tx,
        version: 1,
        spoken: &spoken,
        kept: &mut kept,
    };
    let (queue, frame, never) = (&mut queue, RECONNECT_PAUSE, std::future::pending());
    let turn = super::forward(call, requests, queue, &mut sent, &mut lost, frame, never);
    let turn = tokio::select! {
        turn = turn => turn,
        () = goes => unreachable!("the receiver's end never ends"),
    };
    assert!(matches!(turn, Turn::Ended(_)), "the call ended");
    assert!(kept.is_none(), "the word is let go: a stream stands on 1");
    assert_eq!(sent, 0, "and took no number");
}

/// A full window allows one frame to detect plugin drop and one more for the call to answer.
#[tokio::test(start_paused = true)]
async fn a_dropped_plugins_call_ends_though_its_window_is_full() {
    let (raise, mut queue) = mpsc::channel(OBSERVE_WINDOW + 1);
    for _ in 0..=OBSERVE_WINDOW {
        raise.try_send(raised()).expect("the queue takes an event");
    }
    let (tx, rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async move {
        let _held = rx;
        std::future::pending::<Result<(), tonic::Status>>().await
    };
    let (mut sent, mut lost) = (0, 0);
    let ended = {
        let turn = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE);
        tokio::pin!(turn);
        let waits = tokio::time::timeout(Duration::from_secs(1), &mut turn).await;
        assert!(
            waits.is_err(),
            "the window is full: the turn waits for room"
        );
        drop(raise);
        tokio::time::timeout(2 * RECONNECT_PAUSE, &mut turn).await
    };
    assert!(
        matches!(ended, Ok(None)),
        "the dropped plugin's call ends within two frames"
    );
    assert_eq!(
        u64::try_from(OBSERVE_WINDOW).ok(),
        Some(sent),
        "the window's events were written"
    );
}

/// Check version support before waiting for room or `Left` could block the queue on version 1.
#[tokio::test(start_paused = true)]
async fn a_left_word_is_judged_though_its_calls_window_is_full() {
    use crate::{engine::view::WorkerId, tracking::lease::Membership};
    let models = ["m".to_owned()];
    let left = Membership::Left {
        id: WorkerId(7),
        models: &models,
    };
    let (raise, mut queue) = mpsc::channel(OBSERVE_WINDOW + 1);
    for _ in 0..OBSERVE_WINDOW {
        raise.try_send(raised()).expect("the queue takes an event");
    }
    raise
        .try_send(word(&left))
        .expect("the queue takes the word");
    let (tx, rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async move {
        let _held = rx;
        std::future::pending::<Result<(), tonic::Status>>().await
    };
    // A stream settled on 1 and ended: the version holds, none stands.
    let spoken = Spoken::default();
    drop(spoken.settle(1).expect("the settle"));
    let (mut kept, mut sent, mut lost) = (None, 0, 0);
    let requests = Requests {
        tx,
        version: 1,
        spoken: &spoken,
        kept: &mut kept,
    };
    let (queue, frame, never) = (&mut queue, RECONNECT_PAUSE, std::future::pending());
    let turn = super::forward(call, requests, queue, &mut sent, &mut lost, frame, never);
    let turn = tokio::time::timeout(Duration::from_secs(60), turn).await;
    assert!(
        matches!(turn, Ok(Turn::Moved { .. })),
        "the call yields within the minute"
    );
    assert!(kept.is_some(), "the word is kept for the next call");
    assert_eq!(
        u64::try_from(OBSERVE_WINDOW).ok(),
        Some(sent),
        "the events ahead of the word were written"
    );
}

#[tokio::test(start_paused = true)]
async fn an_event_that_waited_for_room_is_written_once_its_call_reads() {
    let (raise, mut queue) = mpsc::channel(OBSERVE_WINDOW + 1);
    for _ in 0..=OBSERVE_WINDOW {
        raise.try_send(raised()).expect("the queue takes an event");
    }
    let (tx, mut rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async move {
        tokio::time::sleep(Duration::from_secs(1)).await;
        for _ in 0..=OBSERVE_WINDOW {
            if rx.recv().await.is_none() {
                return Err(tonic::Status::aborted("the stream ended early"));
            }
        }
        Ok(())
    };
    let (mut sent, mut lost) = (0, 0);
    let turn = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE);
    let ended = tokio::time::timeout(Duration::from_secs(60), turn).await;
    assert!(matches!(ended, Ok(Some(_))), "the call read and ended");
    assert_eq!(
        u64::try_from(OBSERVE_WINDOW + 1).ok(),
        Some(sent),
        "the event that waited was written, numbered"
    );
}

#[tokio::test(start_paused = true)]
async fn a_call_gone_with_no_outcome_is_said_at_the_frame() {
    let (raise, mut queue) = mpsc::channel(4);
    raise.try_send(raised()).expect("the queue takes an event");
    let (tx, rx) = mpsc::channel(OBSERVE_WINDOW);
    drop(rx);
    let call = std::future::pending::<Result<(), tonic::Status>>();
    let (mut sent, mut lost) = (0, 0);
    let before = tokio::time::Instant::now();
    let ended = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE)
        .await
        .expect("the plugin is loaded");
    assert_eq!(ended.why, "the observe stream took no more events");
    assert_eq!(ended.at, before, "the end is dated where the send saw it");
    let waited = before.elapsed();
    assert!(
        (RECONNECT_PAUSE..RECONNECT_PAUSE * 2).contains(&waited),
        "the wait for the outcome was {waited:?}, not one frame"
    );
}

/// A thread can read the refusal count first and enqueue last.
#[test]
fn a_count_carried_late_moves_no_number_back() {
    let (mut sent, mut lost) = (0_u64, 0_u64);
    assert_eq!(number(&mut sent, &mut lost, 0), 1);
    assert_eq!(number(&mut sent, &mut lost, 2), 4);
    assert_eq!(number(&mut sent, &mut lost, 0), 5);
    assert_eq!(number(&mut sent, &mut lost, 3), 7);
}

/// The relabelling enters the queue after `Left` but carries an older refusal count.
#[tokio::test(start_paused = true)]
async fn a_word_the_calls_version_has_no_kind_for_takes_no_number_and_keeps_its_refusals() {
    use crate::{engine::view::WorkerId, plugins::grpc::view, tracking::lease::Membership};
    let word = |change: Membership<'_>, refusals| proto::ObserveRequest {
        request: Some(proto::observe_request::Request::Event(
            proto::LifecycleEvent {
                seq: refusals,
                event: Some(view::membership(&change)),
            },
        )),
    };
    let models = ["m".to_owned()];
    let left = Membership::Left {
        id: WorkerId(7),
        models: &models,
    };
    let (raise, mut queue) = mpsc::channel(4);
    raise.try_send(word(left, 2)).expect("the queue takes it");
    raise
        .try_send(word(Membership::Relabelled(WorkerId(7)), 0))
        .expect("the queue takes it");
    let (tx, mut rx) = mpsc::channel::<proto::ObserveRequest>(OBSERVE_WINDOW);
    let heard = RefCell::new(Vec::new());
    let told = &heard;
    let call = async move {
        let event = rx.recv().await.expect("the call takes an event");
        let Some(proto::observe_request::Request::Event(event)) = event.request else {
            panic!("an event, not a hello");
        };
        let Some(proto::lifecycle_event::Event::Membership(change)) = event.event else {
            panic!("a membership word");
        };
        told.borrow_mut().push((event.seq, change.kind));
        Err::<(), _>(tonic::Status::unavailable("the plugin went"))
    };
    let (mut sent, mut lost) = (0, 0);
    let ended = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE)
        .await
        .expect("the plugin is loaded");
    assert!(ended.why.contains("the plugin went"), "{}", ended.why);
    let relabelled = proto::membership_change::Kind::Relabelled as i32;
    assert_eq!(heard.into_inner(), [(3, relabelled)]);
    assert_eq!((sent, lost), (1, 2), "the left word took no number");
}

#[tokio::test(start_paused = true)]
async fn an_outage_says_one_line_until_a_call_stood() {
    let (events, lane, raise) = told(0);
    let quick = Duration::from_millis(5);
    let steps = vec![
        Step::Ends(quick),
        Step::Refused,
        Step::Ends(STAND - Duration::from_millis(1)),
        Step::Ends(STAND),
        Step::Ends(quick),
    ];
    let ran = scripted(&lane, &raise, steps).await;
    let opens = ran.opens.borrow();
    let told = events.told.lock();
    assert_eq!(told.len(), 2, "{told:?}");
    // A refused open is asked for again one frame later, never at once.
    assert_eq!(opens[2].duration_since(opens[1]), lane.peer.connect);
    assert_eq!(told[0].0.duration_since(opens[0]), quick);
    assert_eq!(told[1].0.duration_since(opens[3]), STAND);
}

/// Keep outage state outside the turn and update it before notifying a listener that may panic.
#[tokio::test(start_paused = true)]
async fn a_telling_that_panics_is_told_once_an_outage() {
    // `Errors` counts this thread's errors. Keep a second subscriber registered, or a parallel
    // test with no subscriber can decide whether the call site logs by reaching it first.
    let errors = Errors::default();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(errors.clone());
    let (events, lane, raise) = told(1);
    let steps = vec![
        Step::Refused,
        Step::Refused,
        Step::Refused,
        Step::Ends(STAND),
    ];
    let ran = scripted(&lane, &raise, steps).await;
    assert_eq!(ran.opens.borrow().len(), 5, "every step was asked for");
    assert_eq!(events.told.lock().len(), 2, "an outage, then a stand's end");
    assert_eq!(errors.0.load(Ordering::Relaxed), 1, "one turn panicked");
}

/// Pause before retrying so a panicking opener cannot spin on the runtime's shared I/O thread.
#[tokio::test(start_paused = true)]
async fn a_streak_of_panicked_turns_says_one_line_until_a_call_stood() {
    // See `a_telling_that_panics_is_told_once_an_outage` for the second subscriber.
    let errors = Errors::default();
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(errors.clone());
    let (_events, lane, raise) = told(0);
    let steps = vec![
        Step::Panics,
        Step::Panics,
        Step::Panics,
        Step::Ends(STAND),
        Step::Panics,
        Step::Panics,
    ];
    let ran = scripted(&lane, &raise, steps).await;
    let opens = ran.opens.borrow();
    assert_eq!(opens.len(), 7, "every step was asked for");
    for pair in opens.windows(2).take(3) {
        assert_eq!(pair[1].duration_since(pair[0]), RECONNECT_PAUSE);
    }
    assert_eq!(errors.0.load(Ordering::Relaxed), 2, "one line a streak");
}

/// Keep the queue and sequence counters outside the turn so they survive a panic.
#[tokio::test(start_paused = true)]
async fn an_observe_task_that_panics_is_started_again() {
    let (_events, lane, raise) = told(0);
    raise.try_send(raised()).expect("the queue takes an event");
    let steps = vec![Step::Panics, Step::Ends(Duration::from_millis(5))];
    let ran = scripted(&lane, &raise, steps).await;
    assert_eq!(
        *ran.taken.borrow(),
        [1],
        "the event raised before the panic"
    );
}

/// Waiting for the outcome uses up part or all of the pause.
#[tokio::test(start_paused = true)]
async fn the_pause_runs_from_the_instant_an_end_was_seen() {
    let (_events, lane, raise) = told(0);
    let quick = Duration::from_millis(5);
    let steps = vec![Step::Goes(quick), Step::Ends(quick)];
    let ran = scripted(&lane, &raise, steps).await;
    let opens = ran.opens.borrow();
    assert_eq!(opens[1].duration_since(opens[0]), quick + lane.peer.connect);
}

/// Measure `STAND` from open until the outcome or a send first reveals the end.
#[tokio::test(start_paused = true)]
async fn a_call_stood_when_its_end_was_seen_a_stand_after_its_open() {
    for (age, stood) in [(STAND - Duration::from_millis(1), false), (STAND, true)] {
        let (mut sent, mut lost) = (0, 0);
        let (_raise, mut queue) = mpsc::channel(4);
        let (tx, _rx) = mpsc::channel(OBSERVE_WINDOW);
        let call = async move {
            tokio::time::sleep(age).await;
            Err::<(), _>(tonic::Status::unavailable("the plugin went"))
        };
        let ended = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE)
            .await
            .expect("the plugin is loaded");
        assert_eq!(ended.stood, stood, "an outcome {age:?} after the open");

        let (raise, mut queue) = mpsc::channel(4);
        let (tx, rx) = mpsc::channel(OBSERVE_WINDOW);
        let call = async move {
            tokio::time::sleep(age).await;
            drop(rx);
            raise.try_send(raised()).expect("the queue takes an event");
            std::future::pending::<Result<(), tonic::Status>>().await
        };
        let ended = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE)
            .await
            .expect("the plugin is loaded");
        assert_eq!(ended.stood, stood, "a send {age:?} after the open");
    }
}

/// Keep a bounded prefix of plugin text for both `Observe` errors and stream opening faults.
#[tokio::test(start_paused = true)]
async fn an_observe_calls_status_is_cut_at_the_bound() {
    let (_raise, mut queue) = mpsc::channel(4);
    let (tx, _rx) = mpsc::channel(OBSERVE_WINDOW);
    let call = async { Err::<(), _>(tonic::Status::unavailable("x".repeat(10_000))) };
    let (mut sent, mut lost) = (0, 0);
    let ended = forward(call, tx, &mut queue, &mut sent, &mut lost, RECONNECT_PAUSE)
        .await
        .expect("the plugin is loaded");
    let bytes = ended.why.len();
    assert!(bytes <= PEER_TEXT + "...".len(), "{bytes} bytes");
    assert!(ended.why.ends_with("x..."), "{}", ended.why);
}

#[test]
fn a_stream_faults_text_is_cut_at_the_bound() {
    let said = Fault::from("\u{20ac}".repeat(1_000)).to_string();
    assert!(
        said.len() <= PEER_TEXT + "...".len(),
        "{} bytes",
        said.len()
    );
    assert!(said.starts_with('\u{20ac}'), "{said}");
    assert!(said.ends_with("\u{20ac}..."), "{said}");
}

/// With time paused, the one-second retry delay lets several connects fail in five seconds.
#[tokio::test(start_paused = true)]
async fn the_failed_connects_of_one_outage_say_one_line() {
    let (commands, taken) = mpsc::unbounded_channel();
    let mut looping = JoinSet::new();
    looping.spawn(run_commands(taken, Arc::new(Witness::new())));
    let (events, lane, _raise) = told(0);
    assert!(commands.send(Command::Observe(Arc::new(lane))).is_ok());
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert_eq!(events.told.lock().len(), 1, "one line an outage");
}

/// Write the answer without waking the waiter to exercise the final check after timeout.
#[test]
fn an_answer_that_lands_as_the_wait_runs_out_is_read() {
    let events = Arc::new(Counted::default());
    let (lane, _rx) = open_lane(&events, 16);
    let id = lane.next_id();
    lane.send(id, proto::PluginDecide::default()).expect("sent");
    let until = Instant::now() + Duration::from_millis(200);
    let waited = std::thread::scope(|scope| {
        let waiting = scope.spawn(|| lane.wait_answer(id, until));
        std::thread::sleep(Duration::from_millis(20));
        if let Some(place) = lane.pending.lock().place(id) {
            place.answer = Some((lane.witness.stamp(), answer(id)));
        }
        waiting.join()
    });
    assert_eq!(waited.ok().and_then(answered), Some(id));
}
