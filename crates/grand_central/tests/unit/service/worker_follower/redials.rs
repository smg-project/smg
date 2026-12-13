//! The keeper's waits between two dials of its link: how long each is
//! behind a session's end and behind the keeper's start, the part of a
//! second a gateway takes from its name, and the leader a replica names.
//!
//! Each case of a keeper runs on a paused clock against a replica played by
//! hand. The clock moves by the keeper's own waits alone, so the time
//! between two dials is the wait the keeper took between them.
//!
//! The replica listens on a real socket, and a paused clock runs on to the
//! next timer wherever its runtime finds no task to run. A dial is in the
//! kernel's hands for a moment. Where the kernel hands a connection over
//! late, the runtime finds nothing to run, and the clock would run on to
//! the dial's own bound: the dial would fail with no replica reached. So a
//! keeper of these cases holds the clock wherever it waits for its replica
//! ([`ClockHeld`]), and the clock runs through the waits it says alone.

use std::{
    collections::VecDeque,
    fmt,
    future::Future,
    net::{Ipv4Addr, SocketAddr},
    pin::Pin,
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc as blocking, Arc,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use axum::{extract::Request as HttpRequest, Router};
use parking_lot::Mutex;
use tokio::{
    net::TcpListener,
    sync::{
        mpsc::{self, error::TrySendError},
        watch,
    },
    time::{self, Instant},
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{service::Routes, transport::Server};

use super::{
    ending, framed, grpc, held, leads, not_leader, owner, quiet, settings, snapshot, welcome,
    Frames, Served,
};
use crate::{
    service::{
        client::Link,
        proto,
        protocol::{PRINCIPAL_ENTRY, WATCH_LEAD_LOST},
        worker_follower::{
            part_of, run, spawned, Cells, LinkKeeper, Waits, WorkerFollowerSettings, FIRST_RETRY,
            MAX_RETRY, QUICK_FOR, QUICK_RETRY,
        },
    },
    store::MemoryStore,
};

/// The longest a case waits for a dial, on the paused clock: far past
/// every wait of a keeper, so a dial that never comes fails its case with
/// a sentence.
const LONG: Duration = Duration::from_secs(600);

/// The longest one hold of the clock stands, by the process's own clock:
/// far past the moment a dial is in its replica's hands. A keeper that
/// waits for ever lets the clock go behind it, so its case still fails by
/// its own wait ([`LONG`]), with its sentence.
const LET_GO: Duration = Duration::from_secs(60);

/// The wait a keeper said that it takes. Each line a keeper says ahead of
/// a wait states that wait as its `delay`, in the turn of its task that
/// begins the wait.
#[derive(Clone, Default)]
struct Said(Arc<AtomicU64>);

impl Said {
    /// The wait said since the last call, where one was.
    fn take(&self) -> Option<Duration> {
        let nanos = self.0.swap(0, Relaxed).checked_sub(1)?;
        Some(Duration::from_nanos(nanos))
    }
}

impl tracing::Subscriber for Said {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::WARN && metadata.target().ends_with("worker_follower")
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        /// The line's `delay`, kept as a count of nanoseconds and one.
        struct Delay<'a>(&'a AtomicU64);

        impl tracing::field::Visit for Delay<'_> {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                if field.name() == "delay" {
                    self.0.store(spoken(&format!("{value:?}")) + 1, Relaxed);
                }
            }
        }

        event.record(&mut Delay(&self.0));
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

/// The nanoseconds of a wait as a line prints it: a whole number or one
/// with a fraction, in seconds or in a smaller unit, as `250ms` and
/// `1.398s` are.
fn spoken(wait: &str) -> u64 {
    let unit = wait.trim_start_matches(|digit: char| digit.is_ascii_digit() || digit == '.');
    let nanos: u64 = match unit {
        "s" => 1_000_000_000,
        "ms" => 1_000_000,
        "µs" => 1_000,
        "ns" => 1,
        _ => panic!("a wait in a unit the cases do not read: {wait}"),
    };
    let number = &wait[..wait.len() - unit.len()];
    let (whole, part) = number.split_once('.').unwrap_or((number, ""));
    let whole: u64 = whole.parse().expect("a whole number of the unit");
    let (mut read, mut place) = (whole * nanos, nanos);
    for digit in part.bytes() {
        place /= 10;
        read += u64::from(digit - b'0') * place;
    }
    read
}

/// A hold on the paused clock: while one stands, the clock runs on to no
/// timer. A blocking task that runs does that to its runtime's clock. This
/// one runs until its hold is dropped, and lets go by itself behind
/// [`LET_GO`].
struct Hold {
    _held: blocking::Sender<()>,
}

impl Hold {
    fn start() -> Self {
        let (held, let_go) = blocking::channel::<()>();
        drop(tokio::task::spawn_blocking(move || {
            let_go.recv_timeout(LET_GO)
        }));
        Self { _held: held }
    }
}

/// A keeper's loop that holds the paused clock wherever it waits for its
/// replica: through a dial, and while a session stands. A turn of the loop
/// that ends in a wait says that wait ([`Said`]). The clock runs through
/// it, and is held again at the first turn behind its end. A turn inside a
/// said wait leaves the clock to run.
struct ClockHeld<F> {
    run: Pin<Box<F>>,
    said: Said,
    /// The end of the wait the loop said last.
    waits_until: Option<Instant>,
    hold: Option<Hold>,
}

impl<F: Future<Output = ()>> Future for ClockHeld<F> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        let held = &mut *self;
        held.said.take();
        let turn = held.run.as_mut().poll(context);
        let now = Instant::now();
        if let Some(wait) = held.said.take() {
            held.waits_until = Some(now + wait);
        }
        let waits = held.waits_until.is_some_and(|until| now < until);
        if turn.is_ready() || waits {
            held.hold = None;
        } else if held.hold.is_none() {
            held.hold = Some(Hold::start());
        }
        turn
    }
}

/// A case's ear on its keepers. Each keeper of the case starts through it,
/// and it hears the waits they say on the case's thread.
struct Hearing {
    said: Said,
    /// A second subscriber stays registered beside the case's: with one
    /// alone a line is on or off by the thread that reaches it first.
    _beside: tracing::Dispatch,
    _heard: tracing::subscriber::DefaultGuard,
}

impl Hearing {
    fn start() -> Self {
        let said = Said::default();
        let beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let heard = tracing::subscriber::set_default(said.clone());
        Self {
            said,
            _beside: beside,
            _heard: heard,
        }
    }

    /// A keeper of `settings` as [`LinkKeeper::start`] makes it, over a
    /// store and a holder of its own, whose loop holds the clock
    /// ([`ClockHeld`]).
    fn keeping(&self, settings: WorkerFollowerSettings) -> LinkKeeper {
        let store = Arc::new(MemoryStore::new());
        let (objects, call, _) = owner(&store);
        let link = Link::idle();
        let (progress, first_snapshot) = watch::channel(false);
        let run = run(settings, link.clone(), store, objects, call, progress);
        let (task, stop) = spawned(ClockHeld {
            run: Box::pin(run),
            said: self.said.clone(),
            waits_until: None,
            hold: None,
        });
        LinkKeeper {
            link,
            task,
            stop,
            first_snapshot,
            reader: None,
            cells: Cells::default(),
        }
    }
}

/// Waits until `keeper` holds its first snapshot: its session stands, its
/// watch holds a place, and no call of the keeper is on its way.
async fn settled(keeper: &LinkKeeper) {
    let mut taken = keeper.first_snapshot.clone();
    let stands = time::timeout(LONG, taken.wait_for(|taken| *taken)).await;
    let stands = stands.expect("a first snapshot comes in time");
    assert!(stands.is_ok(), "the keeper's task lives");
}

/// What a replica played by hand does with one dial of a keeper.
#[derive(Clone, Copy)]
enum Dial {
    /// It welcomes the session and tells its first watch a snapshot.
    Welcomes,
    /// It answers the hello that it does not lead, and names nobody.
    Refuses,
    /// Each connection of the dial ends at its accept: a dial that reaches
    /// no replica. The address stays the replica's own, where a listener
    /// that stopped and bound again could lose its port to another process.
    Dead,
}

/// The session's word that its replica does not lead, naming nobody.
fn names_nobody() -> proto::ControllerFrame {
    proto::ControllerFrame {
        term: 1,
        frame: Some(proto::controller_frame::Frame::NotLeader(
            proto::NotLeader::default(),
        )),
        ..Default::default()
    }
}

/// What a replica played by hand answers a watch, by the watch's turn.
type Watch = fn(usize) -> axum::response::Response;

/// A replica's watches where a case says nothing of them. The first brings
/// the watcher to a place: the wait starts again at its first length
/// there. Each later one tells nothing and stays open.
fn first_places(watch: usize) -> axum::response::Response {
    match watch {
        0 => grpc([snapshot(7, true)], ""),
        _ => quiet(),
    }
}

/// A watch that its replica takes and ends by its word that it no longer
/// leads under the watch's term: no event, then the controller's `ABORTED`
/// in the controller's own words. A leader whose fence closed ends each
/// watch so, and its sessions stand.
fn leads_no_longer() -> axum::response::Response {
    use std::convert::Infallible;

    use http_body::Frame;

    let mut trailers = http::HeaderMap::new();
    trailers.insert("grpc-status", http::HeaderValue::from_static("10"));
    let words = http::HeaderValue::from_static(WATCH_LEAD_LOST);
    trailers.insert("grpc-message", words);
    let frames = [
        Ok::<_, Infallible>(Frame::data(framed::<proto::WorkerEvent>([]))),
        Ok(Frame::trailers(trailers)),
    ];
    let body = http_body_util::StreamBody::new(tokio_stream::iter(frames));
    axum::response::Response::builder()
        .header("content-type", "application/grpc")
        .body(axum::body::Body::new(body))
        .unwrap()
}

/// A replica played by hand that stamps each dial: it accepts every
/// connection itself and does with it what its script says of that turn.
///
/// A dial is the connections of one instant. A channel whose connection
/// ended connects once more for the call it carries, so a dial that
/// reaches no replica makes more connections than one, all at its own
/// instant on the paused clock: they are one turn and one stamp. A keeper
/// dials its address at no instant twice.
struct Replica {
    address: SocketAddr,
    /// The instant of each dial, in order: its first connection's accept.
    dials: mpsc::UnboundedReceiver<Instant>,
    /// The name each dial stated at its `Leader` ask, with that instant.
    names: mpsc::UnboundedReceiver<(String, Instant)>,
    /// Each session's frames, as it opens.
    sessions: mpsc::UnboundedReceiver<Frames>,
    /// The instant of each watch the replica was asked, in order.
    watches: mpsc::UnboundedReceiver<Instant>,
    _served: Served,
}

impl Replica {
    /// Serves until it is dropped. `dial` says what each dial meets, by
    /// its turn.
    async fn start(dial: fn(usize) -> Dial) -> Self {
        Self::taking(dial, first_places, None).await
    }

    /// As [`Self::start`], and `watch` says what each watch is answered.
    async fn watched(dial: fn(usize) -> Dial, watch: Watch) -> Self {
        Self::taking(dial, watch, None).await
    }

    /// As [`Self::start`], but handed its connections late: it takes one
    /// connection at a thread's word, once in a millisecond of the
    /// process's clock. A connection waits for that word as one waits for
    /// a kernel under load, and the case's runtime finds nothing to run
    /// meanwhile.
    async fn late(dial: fn(usize) -> Dial) -> Self {
        let (say, word) = mpsc::channel(1);
        std::thread::spawn(move || {
            // The thread ends where the replica that hears it is dropped.
            while !matches!(say.try_send(()), Err(TrySendError::Closed(()))) {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        Self::taking(dial, first_places, Some(word)).await
    }

    /// A replica that takes each connection as it comes, or one at each
    /// `word` where it has one. `watch` answers each watch, by its turn.
    async fn taking(
        dial: fn(usize) -> Dial,
        watch: Watch,
        mut word: Option<mpsc::Receiver<()>>,
    ) -> Self {
        let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = socket.local_addr().unwrap();
        let (stamped, dials) = mpsc::unbounded_channel();
        let (named, names) = mpsc::unbounded_channel();
        let (opened, sessions) = mpsc::unbounded_channel();
        let (asked, asks) = mpsc::unbounded_channel();
        let (accepted, incoming) = mpsc::unbounded_channel();
        // What the hello of each connection the server holds is answered,
        // in the order of the accepts: a keeper dials one at a time.
        let answers = Arc::new(Mutex::new(VecDeque::new()));
        let mut served = Served::new();
        let queued = Arc::clone(&answers);
        served.spawn(async move {
            // The dials so far, and the instant of the last one.
            let (mut turns, mut last) = (0, None);
            loop {
                let taken = match &mut word {
                    None => socket.accept().await,
                    // The connection that stands at the word, with no
                    // wait for one.
                    Some(word) => {
                        if word.recv().await.is_none() {
                            break;
                        }
                        let step = socket.poll_accept(&mut Context::from_waker(Waker::noop()));
                        let Poll::Ready(taken) = step else {
                            continue;
                        };
                        taken
                    }
                };
                let Ok((stream, _)) = taken else {
                    break;
                };
                let now = Instant::now();
                if last != Some(now) {
                    turns += 1;
                    last = Some(now);
                    let _ = stamped.send(now);
                }
                match dial(turns - 1) {
                    Dial::Dead => drop(stream),
                    answer => {
                        stream.set_nodelay(true).unwrap();
                        queued.lock().push_back(answer);
                        let _ = accepted.send(Ok::<_, std::io::Error>(stream));
                    }
                }
            }
            Ok(())
        });
        let watches = Arc::new(AtomicUsize::new(0));
        let routes = Router::new().fallback(move |request: HttpRequest| {
            let (named, opened, asked) = (named.clone(), opened.clone(), asked.clone());
            let (answers, watches) = (Arc::clone(&answers), Arc::clone(&watches));
            async move {
                let path = request.uri().path();
                if path.ends_with("/Leader") {
                    let name = request.headers().get(PRINCIPAL_ENTRY);
                    let name = name.and_then(|name| name.to_str().ok()).unwrap_or_default();
                    let _ = named.send((name.to_owned(), Instant::now()));
                    return grpc([leads()], "0");
                }
                if path.ends_with("/Session") {
                    let answer = answers.lock().pop_front();
                    return match answer.expect("a hello follows its dial's accept") {
                        Dial::Welcomes => {
                            let (frames, response) = held([welcome()]);
                            opened.send(frames).unwrap();
                            response
                        }
                        // The frame, then the status a replica that does
                        // not lead ends the stream with.
                        Dial::Refuses | Dial::Dead => grpc([names_nobody()], "9"),
                    };
                }
                if path.ends_with("/Decide") {
                    return grpc::<proto::DecideAnswer>([], "");
                }
                assert!(path.ends_with("/WatchWorkers"));
                let _ = asked.send(Instant::now());
                watch(watches.fetch_add(1, Relaxed))
            }
        });
        served.spawn(
            Server::builder()
                .add_routes(Routes::from(routes))
                .serve_with_incoming(UnboundedReceiverStream::new(incoming)),
        );
        Self {
            address,
            dials,
            names,
            sessions,
            watches: asks,
            _served: served,
        }
    }

    /// The instant of the replica's next dial.
    async fn dial(&mut self) -> Instant {
        time::timeout(LONG, self.dials.recv())
            .await
            .expect("a dial comes in time")
            .expect("the replica serves")
    }

    /// The name the next dial stated, and its instant.
    async fn name(&mut self) -> (String, Instant) {
        time::timeout(LONG, self.names.recv())
            .await
            .expect("a dial comes in time")
            .expect("the replica serves")
    }

    /// The frames of the next session the replica welcomed.
    async fn session(&mut self) -> Frames {
        time::timeout(LONG, self.sessions.recv())
            .await
            .expect("a session opens in time")
            .expect("the replica serves")
    }

    /// The instant of the next watch the replica was asked.
    async fn watch(&mut self) -> Instant {
        time::timeout(LONG, self.watches.recv())
            .await
            .expect("a watch comes in time")
            .expect("the replica serves")
    }
}

/// The instant of the dial that the doubling alone makes fourth behind a
/// session's end: a quarter second, a half, one and two.
const DOUBLED_FOURTH: Duration = Duration::from_millis(3_750);

/// A keeper of the cases' gateway at `replica`, whose first session stood a
/// minute when its replica said that it does not lead, naming nobody: the
/// keeper, and the instant of that word. The minute is far past the quick
/// time that the keeper's own start began.
///
/// The keeper holds the clock while its session stands, so the minute
/// passes by the case's hand, once the session's calls have landed.
async fn told_after_a_minute(hearing: &Hearing, replica: &mut Replica) -> (LinkKeeper, Instant) {
    let keeper = hearing.keeping(settings(replica.address));
    replica.dial().await;
    let session = replica.session().await;
    settled(&keeper).await;
    time::advance(Duration::from_secs(60)).await;
    let word = Instant::now();
    let frame = http_body::Frame::data(framed([names_nobody()]));
    session.send(Ok(frame)).unwrap();
    (keeper, word)
}

/// A controller that stops and starts again in place: the session stands a
/// minute, and its replica says that it does not lead. Four dials are
/// answered so, the fifth reaches no replica, and the sixth is welcomed.
/// The first three come where the doubling alone puts them, to the
/// millisecond: a quarter second behind the word, a half second behind
/// that, and a second behind that. The fourth comes a second and the
/// gateway's part behind the third, where the doubling waited two, and
/// each later one a second behind the one before: the welcome comes 4.75
/// seconds and the part behind the word.
#[tokio::test(start_paused = true)]
async fn a_controller_that_starts_again_in_place_is_dialed_a_second_apart() {
    let hearing = Hearing::start();
    let mut replica = Replica::start(|turn| match turn {
        0 | 6 => Dial::Welcomes,
        5 => Dial::Dead,
        _ => Dial::Refuses,
    })
    .await;
    let (keeper, word) = told_after_a_minute(&hearing, &mut replica).await;
    let mut behind = Vec::new();
    for _ in 0..6 {
        behind.push(replica.dial().await.duration_since(word));
    }
    let doubled = [250, 750, 1_750].map(Duration::from_millis);
    assert_eq!(behind[..3], doubled, "as the doubling alone dials");
    let fourth = doubled[2] + QUICK_RETRY + part_of("test-gateway");
    assert!(fourth < DOUBLED_FOURTH, "sooner than the doubling's fourth");
    assert_eq!(
        behind[3..],
        [fourth, fourth + QUICK_RETRY, fourth + QUICK_RETRY * 2],
        "the fourth answer, a dial that reaches no replica, and the welcome"
    );
    let _welcomed = replica.session().await;
    keeper.stop().await;
}

/// The price of the part, as it is: a welcome can come the gateway's part
/// of a second later than the doubling alone would have met it. The
/// replica answers nothing until the keeper's fourth dial has passed. The
/// doubling's fourth dial came 3.75 seconds behind the word and would have
/// been welcomed. The keeper's fourth came ahead of it and its fifth is
/// the one welcomed, the part behind those 3.75 seconds.
#[tokio::test(start_paused = true)]
async fn a_welcome_can_come_the_gateways_part_later_than_the_doubling_met_it() {
    let hearing = Hearing::start();
    let mut replica = Replica::start(|turn| match turn {
        0 | 5 => Dial::Welcomes,
        _ => Dial::Dead,
    })
    .await;
    let (keeper, word) = told_after_a_minute(&hearing, &mut replica).await;
    let mut behind = Vec::new();
    for _ in 0..5 {
        behind.push(replica.dial().await.duration_since(word));
    }
    let part = part_of("test-gateway");
    assert!(part > Duration::ZERO, "a name with a part");
    assert!(behind[3] < DOUBLED_FOURTH, "the fourth dial, unanswered");
    assert_eq!(behind[4], DOUBLED_FOURTH + part, "the welcome");
    let _welcomed = replica.session().await;
    keeper.stop().await;
}

/// A controller that stays away: for 30 seconds from the keeper's start
/// the dials come a second apart, and behind them the wait doubles on to
/// five seconds. No dial reaches a replica. The first three waits are the
/// doubling's: a quarter second, a half and one. The fourth is a second
/// and the gateway's part, and each later wait that begins inside the 30
/// seconds is a second. The waits that begin behind them are two, four,
/// five and five.
#[tokio::test(start_paused = true)]
async fn a_controller_that_stays_away_is_dialed_less_often_behind_thirty_seconds() {
    let hearing = Hearing::start();
    let mut replica = Replica::start(|_| Dial::Dead).await;
    let keeper = hearing.keeping(settings(replica.address));
    let started = replica.dial().await;
    let mut dials = vec![Duration::ZERO];
    // Every dial inside the 30 seconds, the first one behind them, and
    // the four behind that one.
    let mut later = 0;
    while later < 5 {
        let dial = replica.dial().await.duration_since(started);
        later += usize::from(dial >= QUICK_FOR);
        dials.push(dial);
    }
    let waits: Vec<_> = dials.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let quick = waits.len() - 4;
    let doubled = [250, 500, 1_000].map(Duration::from_millis);
    assert_eq!(waits[..3], doubled, "as the doubling alone waits");
    assert_eq!(waits[3], QUICK_RETRY + part_of("test-gateway"));
    assert!(quick > 28, "{quick} waits began inside the 30 seconds");
    assert!(
        waits[4..quick].iter().all(|wait| *wait == QUICK_RETRY),
        "{waits:?}"
    );
    let seconds = [2, 4, 5, 5].map(Duration::from_secs);
    assert_eq!(waits[quick..], seconds, "behind the 30 seconds");
    assert_eq!(seconds[3], MAX_RETRY);
    keeper.stop().await;
}

/// A dial that its replica is handed late is stamped at its own instant.
/// The replica takes its connections at a thread's word, once in a
/// millisecond of the process's clock, as a kernel under load hands them
/// over, and no dial reaches a replica. The keeper holds the clock through
/// each dial, so its first five waits read as they do against a replica
/// that takes each connection at once. With no hold the runtime finds
/// nothing to run while a connection waits, and the clock runs on to the
/// dial's bound.
#[tokio::test(start_paused = true)]
async fn a_dial_handed_over_late_is_stamped_at_its_own_instant() {
    let hearing = Hearing::start();
    let mut replica = Replica::late(|_| Dial::Dead).await;
    let keeper = hearing.keeping(settings(replica.address));
    let mut dials = vec![replica.dial().await];
    for _ in 0..5 {
        dials.push(replica.dial().await);
    }
    let waits: Vec<_> = dials.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let doubled = [250, 500, 1_000].map(Duration::from_millis);
    assert_eq!(waits[..3], doubled, "as the doubling alone waits");
    let part = part_of("test-gateway");
    assert_eq!(waits[3..], [QUICK_RETRY + part, QUICK_RETRY], "{waits:?}");
    keeper.stop().await;
}

/// Two gateways of two names that lose their controller at one instant
/// dial it at one instant three times more, as the doubling alone has
/// them, and at two instants from their fourth dial on: each waits its own
/// part of a second longer there, once. A part is under a second. Both
/// keepers start at one instant against a replica that does not lead.
#[tokio::test(start_paused = true)]
async fn two_gateways_of_two_names_dial_at_two_instants_from_their_fourth_dial() {
    let hearing = Hearing::start();
    let mut replica = Replica::start(|_| Dial::Refuses).await;
    let names = ["gateway-a", "gateway-b"];
    let parts = names.map(part_of);
    assert_ne!(parts[0], parts[1], "two names, two parts");
    assert!(parts.iter().all(|part| *part < Duration::from_secs(1)));
    assert_eq!(part_of(names[0]), parts[0], "one name, one part");
    let started = Instant::now();
    let keepers = names.map(|name| {
        let named = WorkerFollowerSettings {
            gateway_id: name.to_owned(),
            ..settings(replica.address)
        };
        hearing.keeping(named)
    });
    // Six dials of each gateway, as they come.
    let mut dials: [Vec<Duration>; 2] = Default::default();
    for _ in 0..12 {
        let (name, at) = replica.name().await;
        let gateway = names.iter().position(|known| *known == name);
        dials[gateway.expect("a name of the two")].push(at.duration_since(started));
    }
    let doubled = [0, 250, 750, 1_750].map(Duration::from_millis);
    for (dialed, part) in dials.iter().zip(parts) {
        assert_eq!(dialed[..4], doubled, "at one instant with the other");
        let fifth = doubled[3] + QUICK_RETRY + part;
        assert_eq!(dialed[4..], [fifth, fifth + QUICK_RETRY]);
    }
    for keeper in keepers {
        keeper.stop().await;
    }
}

#[tokio::test(start_paused = true)]
async fn a_gateway_tries_controller_addresses_in_order_and_wraps_when_the_session_ends() {
    let hearing = Hearing::start();
    let mut first = Replica::start(|turn| match turn {
        0 => Dial::Dead,
        _ => Dial::Welcomes,
    })
    .await;
    let mut second = Replica::start(|_| Dial::Refuses).await;
    let mut third = Replica::start(|_| Dial::Welcomes).await;
    let addresses = format!("{},{},{}", first.address, second.address, third.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);
    settled(&keeper).await;

    let down = first.dial().await;
    let refused = second.dial().await;
    let welcomed = third.watch().await;
    assert_eq!(refused - down, FIRST_RETRY);
    assert_eq!(welcomed - refused, FIRST_RETRY * 2);

    let session = third.session().await;
    session.send(Ok(ending("0"))).expect("end the session");
    assert_eq!(first.watch().await - welcomed, FIRST_RETRY);
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_failed_redirect_does_not_restart_the_list_of_controller_addresses() {
    let hearing = Hearing::start();
    let mut first = Replica::start(|_| Dial::Welcomes).await;
    let mut next = Replica::start(|_| Dial::Welcomes).await;
    let mut leader = Replica::start(|_| Dial::Dead).await;
    let addresses = format!("{},{}", first.address, next.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);
    settled(&keeper).await;

    let start = first.watch().await;
    let frame = http_body::Frame::data(framed([not_leader(leader.address)]));
    first.session().await.send(Ok(frame)).expect("redirect");
    assert_eq!(leader.dial().await, start);
    assert_eq!(next.watch().await - start, FIRST_RETRY);
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn after_two_redirects_the_gateway_resumes_the_list_of_controller_addresses() {
    let hearing = Hearing::start();
    let mut initial = Replica::start(|_| Dial::Welcomes).await;
    let mut next = Replica::start(|_| Dial::Welcomes).await;
    let mut last = Replica::start(|_| Dial::Dead).await;
    let mut first_redirect = Replica::watched(|_| Dial::Welcomes, |_| quiet()).await;
    let mut second_redirect = Replica::watched(|_| Dial::Welcomes, |_| quiet()).await;
    let addresses = format!("{},{},{}", initial.address, next.address, last.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);
    settled(&keeper).await;

    let start = initial.dial().await;
    for (replica, leader) in [
        (&mut initial, first_redirect.address),
        (&mut first_redirect, second_redirect.address),
        (&mut second_redirect, last.address),
    ] {
        assert_eq!(replica.watch().await, start, "no wait for a named leader");
        let frame = http_body::Frame::data(framed([not_leader(leader)]));
        replica.session().await.send(Ok(frame)).expect("redirect");
    }
    assert_eq!(next.watch().await - start, FIRST_RETRY);
    assert!(last.dials.try_recv().is_err(), "no third redirect");
    keeper.stop().await;
}

/// A leader that a replica names is dialed at once, behind a session that
/// stood too: no wait and no part of a second stand ahead of that dial.
/// The leader's session ends with no word at once: the keeper then waits a
/// quarter second, as the doubling alone has it, and dials the replica its
/// settings name.
#[tokio::test(start_paused = true)]
async fn a_named_leader_is_dialed_at_once_behind_a_session_that_stood() {
    let hearing = Hearing::start();
    let mut seed = Replica::start(|_| Dial::Welcomes).await;
    let mut leader = Replica::start(|_| Dial::Welcomes).await;
    let keeper = hearing.keeping(settings(seed.address));
    seed.dial().await;
    let session = seed.session().await;
    // The keeper holds the clock while its session stands: the minute
    // passes by the case's hand, once the session's calls have landed.
    settled(&keeper).await;
    time::advance(Duration::from_secs(60)).await;
    let word = Instant::now();
    let frame = http_body::Frame::data(framed([not_leader(leader.address)]));
    session.send(Ok(frame)).unwrap();
    assert_eq!(leader.dial().await, word, "at once");
    // A clean end names nobody.
    let led = leader.session().await;
    led.send(Ok(ending("0"))).unwrap();
    let again = seed.dial().await.duration_since(word);
    assert_eq!(again, FIRST_RETRY);
    keeper.stop().await;
}

/// A session that ends inside five seconds of its welcome starts no quick
/// time. The wait behind it is the doubling's own, as it was before a
/// quick time stood: a controller that welcomes each session and ends it at
/// once is dialed as one that refuses each, up to five seconds apart. A
/// session that stood five seconds starts the quick time again. The wait
/// behind it is cut at a second, whatever it had grown to, and takes the
/// part: the first wait that the time cuts. Behind the time the wait
/// doubles on from the cut.
#[test]
fn a_session_that_ends_at_once_starts_no_quick_time() {
    let start = Instant::now();
    let at = |seconds| start + Duration::from_secs(seconds);
    let part = part_of("test-gateway");
    let mut waits = Waits::of("test-gateway", start);
    // Behind the quick time of the keeper's start: the doubling alone.
    let taken = [40, 41, 42, 43, 46, 51].map(|seconds| waits.next(at(seconds)));
    let millis = [250, 500, 1000, 2000, 4000, 5000].map(Duration::from_millis);
    assert_eq!(taken, millis, "no wait is cut, and none takes the part");
    waits.ended(at(100), at(104));
    assert_eq!(waits.next(at(104)), MAX_RETRY, "it stood four seconds");
    waits.ended(at(110), at(115));
    assert_eq!(waits.next(at(115)), QUICK_RETRY + part, "it stood five");
    assert_eq!(waits.next(at(116)), QUICK_RETRY, "one part a quick time");
    let behind = at(115) + QUICK_FOR;
    let doubling = [0, 2, 6].map(|later| waits.next(behind + Duration::from_secs(later)));
    assert_eq!(doubling, [2, 4, 5].map(Duration::from_secs));
}

/// The dials that reach no replica ahead of the welcome, in the cases of a
/// watch that its controller ends: by then the quick time of the keeper's
/// start is long over, and its wait stands at five seconds.
const AWAY: usize = 40;

/// A keeper of the cases' gateway at `replica`, which stays away for
/// [`AWAY`] dials and then welcomes it: the keeper, as its session opens.
/// The wait ahead of the welcome is the doubling's longest.
async fn welcomed_behind_an_absence(hearing: &Hearing, replica: &mut Replica) -> LinkKeeper {
    let keeper = hearing.keeping(settings(replica.address));
    let mut dials = Vec::new();
    for _ in 0..=AWAY {
        dials.push(replica.dial().await);
    }
    let last = dials[AWAY] - dials[AWAY - 1];
    assert_eq!(last, MAX_RETRY, "the wait ahead of the welcome");
    keeper
}

/// A controller that starts again and then leads nobody for a moment. It
/// welcomes the keeper behind a long absence, takes its watch, and ends
/// that watch by its word that it no longer leads. The session stands, and
/// the keeper's wait stood at five seconds. The keeper asks again a second
/// and the gateway's part behind that word all the same, on the same
/// session, and reads the list there.
#[tokio::test(start_paused = true)]
async fn a_watch_ended_by_a_controller_that_no_longer_leads_is_asked_again_a_second_behind() {
    let hearing = Hearing::start();
    let mut replica = Replica::watched(
        |turn| {
            if turn < AWAY {
                Dial::Dead
            } else {
                Dial::Welcomes
            }
        },
        |watch| match watch {
            0 => leads_no_longer(),
            1 => grpc([snapshot(7, true)], ""),
            _ => quiet(),
        },
    )
    .await;
    let keeper = welcomed_behind_an_absence(&hearing, &mut replica).await;
    let word = replica.watch().await;
    let read = replica.watch().await.duration_since(word);
    assert_eq!(
        read,
        QUICK_RETRY + part_of("test-gateway"),
        "a second and the gateway's part behind the word"
    );
    settled(&keeper).await;
    let _welcomed = replica.session().await;
    assert!(replica.sessions.try_recv().is_err(), "one session alone");
    keeper.stop().await;
}

/// How often a keeper asks while nobody leads. Its controller ends the
/// watch by its word that it no longer leads, and refuses each watch
/// behind it. The first ask comes a second and the gateway's part behind
/// the word. For 30 seconds from the word each later ask comes a second
/// behind the one before, and the waits that begin behind them are two,
/// four, five and five seconds: no ask comes sooner than a second behind
/// the one before it, and the session stands throughout.
#[tokio::test(start_paused = true)]
async fn a_keeper_asks_a_second_apart_for_thirty_seconds_while_nobody_leads() {
    let hearing = Hearing::start();
    let mut replica = Replica::watched(
        |turn| {
            if turn < AWAY {
                Dial::Dead
            } else {
                Dial::Welcomes
            }
        },
        |watch| match watch {
            0 => leads_no_longer(),
            // A watch refused while nobody leads.
            _ => grpc::<proto::WorkerEvent>([], "14"),
        },
    )
    .await;
    let keeper = welcomed_behind_an_absence(&hearing, &mut replica).await;
    let word = replica.watch().await;
    let mut asks = vec![Duration::ZERO];
    // Every ask inside the 30 seconds, the first one behind them, and the
    // four behind that one.
    let mut later = 0;
    while later < 5 {
        let ask = replica.watch().await.duration_since(word);
        later += usize::from(ask >= QUICK_FOR);
        asks.push(ask);
    }
    let waits: Vec<_> = asks.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let quick = waits.len() - 4;
    assert_eq!(waits[0], QUICK_RETRY + part_of("test-gateway"));
    assert!(quick > 28, "{quick} waits began inside the 30 seconds");
    assert!(
        waits[1..quick].iter().all(|wait| *wait == QUICK_RETRY),
        "{waits:?}"
    );
    let seconds = [2, 4, 5, 5].map(Duration::from_secs);
    assert_eq!(waits[quick..], seconds, "behind the 30 seconds");
    let _welcomed = replica.session().await;
    assert!(replica.sessions.try_recv().is_err(), "one session alone");
    keeper.stop().await;
}
