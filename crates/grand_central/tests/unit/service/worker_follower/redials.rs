//! When the runtime goes idle waiting for the kernel, Tokio can advance paused time straight to the
//! dial timeout. `ClockHeld` lets time advance automatically only through logged waits.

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
use tonic::{
    service::Routes,
    transport::{server::TcpIncoming, Identity, Server, ServerTlsConfig},
};

use super::{
    ending, framed, grpc, held, leads, not_leader, owner, quiet, settings, snapshot, welcome,
    Authority, Frames, Served,
};
use crate::{
    service::{
        client::{Link, ANSWER_WAIT},
        controller::tls::install_crypto_provider,
        proto,
        protocol::{PRINCIPAL_ENTRY, WATCH_LEAD_LOST},
        worker_follower::{
            part_of, run, spawned, Cells, LinkKeeper, PemFile, Tls, Waits, WorkerFollowerSettings,
            FAILED_COOLDOWN, FIRST_RETRY, MAX_RETRY, MULTI_DIAL_WAIT, QUICK_FOR, QUICK_RETRY,
        },
    },
    store::MemoryStore,
};

const LONG: Duration = Duration::from_secs(600);

const LET_GO: Duration = Duration::from_secs(60);

#[derive(Debug)]
struct RetryEvent {
    at: Instant,
    address: String,
    error: String,
    skipped: Option<String>,
}

#[derive(Clone, Default)]
struct Said {
    delay: Arc<AtomicU64>,
    skipped: Arc<Mutex<Vec<String>>>,
    retries: Option<mpsc::UnboundedSender<RetryEvent>>,
}

impl Said {
    fn take(&self) -> Option<Duration> {
        let nanos = self.delay.swap(0, Relaxed).checked_sub(1)?;
        Some(Duration::from_nanos(nanos))
    }

    fn skipped(&self) -> Vec<String> {
        self.skipped.lock().clone()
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
        #[derive(Default)]
        struct Fields {
            address: String,
            error: String,
            delay: Option<String>,
            skipped: Option<String>,
        }

        impl tracing::field::Visit for Fields {
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                match field.name() {
                    "address" => self.address = value.to_owned(),
                    "skipped" => self.skipped = Some(value.to_owned()),
                    _ => {}
                }
            }

            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                match field.name() {
                    "error" => self.error = format!("{value:?}"),
                    "delay" => self.delay = Some(format!("{value:?}")),
                    _ => {}
                }
            }
        }

        let mut fields = Fields::default();
        event.record(&mut fields);
        if let Some(skipped) = &fields.skipped {
            self.skipped.lock().push(skipped.clone());
        }
        if let Some(delay) = fields.delay {
            self.delay.store(spoken(&delay) + 1, Relaxed);
            if let Some(retries) = &self.retries {
                let _ = retries.send(RetryEvent {
                    at: Instant::now(),
                    address: fields.address,
                    error: fields.error,
                    skipped: fields.skipped,
                });
            }
        }
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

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

struct ClockHeld<F> {
    run: Pin<Box<F>>,
    said: Said,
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

struct Hearing {
    said: Said,
    _beside: tracing::Dispatch,
    _heard: tracing::subscriber::DefaultGuard,
}

impl Hearing {
    fn start() -> Self {
        Self::with_said(Said::default())
    }

    fn recording_retries() -> (Self, mpsc::UnboundedReceiver<RetryEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let said = Said {
            retries: Some(tx),
            ..Said::default()
        };
        (Self::with_said(said), rx)
    }

    fn with_said(said: Said) -> Self {
        let beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
        let heard = tracing::subscriber::set_default(said.clone());
        Self {
            said,
            _beside: beside,
            _heard: heard,
        }
    }

    fn keeping(&self, settings: WorkerFollowerSettings) -> LinkKeeper {
        let store = Arc::new(MemoryStore::new());
        let (objects, call, _) = owner(&store);
        let link = Link::idle();
        let (progress, first_snapshot) = watch::channel(false);
        let kept_store = Arc::clone(&store);
        let run = run(settings, link.clone(), store, objects, call, progress);
        let (task, stop) = spawned(ClockHeld {
            run: Box::pin(run),
            said: self.said.clone(),
            waits_until: None,
            hold: None,
        });
        LinkKeeper {
            link,
            store: kept_store,
            task,
            stop,
            first_snapshot,
            reader: None,
            cells: Cells::default(),
        }
    }

    fn skipped(&self) -> Vec<String> {
        self.said.skipped()
    }
}

async fn settled(keeper: &LinkKeeper) {
    let mut taken = keeper.first_snapshot.clone();
    let stands = time::timeout(LONG, taken.wait_for(|taken| *taken)).await;
    let stands = stands.expect("a first snapshot comes in time");
    assert!(stands.is_ok(), "the keeper's task lives");
}

#[derive(Clone, Copy)]
enum Dial {
    Welcomes,
    Refuses,
    Names(SocketAddr),
    /// Drop each accepted connection to simulate an unreachable replica without risking
    /// another process taking the port on rebind.
    Dead,
}

fn names_nobody() -> proto::ControllerFrame {
    proto::ControllerFrame {
        term: 1,
        frame: Some(proto::controller_frame::Frame::NotLeader(
            proto::NotLeader::default(),
        )),
        ..Default::default()
    }
}

type Watch = fn(usize) -> axum::response::Response;

fn first_places(watch: usize) -> axum::response::Response {
    match watch {
        0 => grpc([snapshot(7, true)], ""),
        _ => quiet(),
    }
}

/// When the leadership fence closes, the controller ends watches with `ABORTED` and
/// `WATCH_LEAD_LOST` but leaves sessions open.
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

/// Group accepts at one paused instant into one dial, timed by the first accept, because a channel
/// reconnects for its pending call if the connection ends; no keeper here dials one address twice
/// at one instant.
struct Replica {
    address: SocketAddr,
    dials: mpsc::UnboundedReceiver<Instant>,
    names: mpsc::UnboundedReceiver<(String, Instant)>,
    sessions: mpsc::UnboundedReceiver<Frames>,
    watches: mpsc::UnboundedReceiver<Instant>,
    _served: Served,
}

impl Replica {
    async fn start(dial: impl FnMut(usize) -> Dial + Send + 'static) -> Self {
        Self::taking(dial, first_places, None).await
    }

    async fn watched(dial: impl FnMut(usize) -> Dial + Send + 'static, watch: Watch) -> Self {
        Self::taking(dial, watch, None).await
    }

    async fn late(dial: impl FnMut(usize) -> Dial + Send + 'static) -> Self {
        let (say, word) = mpsc::channel(1);
        std::thread::spawn(move || {
            while !matches!(say.try_send(()), Err(TrySendError::Closed(()))) {
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        Self::taking(dial, first_places, Some(word)).await
    }

    async fn taking(
        mut dial: impl FnMut(usize) -> Dial + Send + 'static,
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
        // Queue hello responses in accept order because a keeper dials one at a time.
        let answers = Arc::new(Mutex::new(VecDeque::new()));
        let mut served = Served::new();
        let queued = Arc::clone(&answers);
        served.spawn(async move {
            let (mut turns, mut last) = (0, None);
            loop {
                let taken = match &mut word {
                    None => socket.accept().await,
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
                        Dial::Names(leader) => grpc([not_leader(leader)], "9"),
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

    async fn dial(&mut self) -> Instant {
        time::timeout(LONG, self.dials.recv())
            .await
            .expect("a dial comes in time")
            .expect("the replica serves")
    }

    async fn name(&mut self) -> (String, Instant) {
        time::timeout(LONG, self.names.recv())
            .await
            .expect("a dial comes in time")
            .expect("the replica serves")
    }

    async fn session(&mut self) -> Frames {
        time::timeout(LONG, self.sessions.recv())
            .await
            .expect("a session opens in time")
            .expect("the replica serves")
    }

    async fn watch(&mut self) -> Instant {
        time::timeout(LONG, self.watches.recv())
            .await
            .expect("a watch comes in time")
            .expect("the replica serves")
    }
}

const DOUBLED_FOURTH: Duration = Duration::from_millis(3_750);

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

#[tokio::test(start_paused = true)]
async fn a_controller_that_stays_away_is_dialed_less_often_behind_thirty_seconds() {
    let hearing = Hearing::start();
    let mut replica = Replica::start(|_| Dial::Dead).await;
    let keeper = hearing.keeping(settings(replica.address));
    let started = replica.dial().await;
    let mut dials = vec![Duration::ZERO];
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

#[tokio::test(start_paused = true)]
async fn a_named_leader_is_dialed_at_once_behind_a_session_that_stood() {
    let hearing = Hearing::start();
    let mut seed = Replica::start(|_| Dial::Welcomes).await;
    let mut leader = Replica::start(|_| Dial::Welcomes).await;
    let keeper = hearing.keeping(settings(seed.address));
    seed.dial().await;
    let session = seed.session().await;
    settled(&keeper).await;
    time::advance(Duration::from_secs(60)).await;
    let word = Instant::now();
    let frame = http_body::Frame::data(framed([not_leader(leader.address)]));
    session.send(Ok(frame)).unwrap();
    assert_eq!(leader.dial().await, word, "at once");
    let led = leader.session().await;
    led.send(Ok(ending("0"))).unwrap();
    let again = seed.dial().await.duration_since(word);
    assert_eq!(again, FIRST_RETRY);
    keeper.stop().await;
}

#[test]
fn a_session_that_ends_at_once_starts_no_quick_time() {
    let start = Instant::now();
    let at = |seconds| start + Duration::from_secs(seconds);
    let part = part_of("test-gateway");
    let mut waits = Waits::of("test-gateway", start);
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

const AWAY: usize = 40;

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
            _ => grpc::<proto::WorkerEvent>([], "14"),
        },
    )
    .await;
    let keeper = welcomed_behind_an_absence(&hearing, &mut replica).await;
    let word = replica.watch().await;
    let mut asks = vec![Duration::ZERO];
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

#[tokio::test(start_paused = true)]
async fn a_failed_redirect_skips_the_dead_address_when_rotating_to_peers() {
    let hearing = Hearing::start();
    let mut dead = Replica::start(|_| Dial::Dead).await;
    let dead_addr = dead.address;
    let mut standby = Replica::start(move |turn| match turn {
        0 => Dial::Names(dead_addr),
        _ => Dial::Welcomes,
    })
    .await;
    let addresses = format!("{},{}", standby.address, dead.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);

    let start = standby.dial().await;
    assert_eq!(
        dead.dial().await,
        start,
        "initial redirect dials named leader"
    );
    assert_eq!(
        standby.watch().await - start,
        FIRST_RETRY,
        "next dial skips dead and goes straight to standby"
    );
    settled(&keeper).await;
    assert!(
        dead.dials.try_recv().is_err(),
        "dead address is not redialed after redirect failure"
    );
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_stale_redirect_to_a_recently_failed_leader_is_skipped_until_standby_leads() {
    let hearing = Hearing::start();
    let mut leader = Replica::start(|turn| match turn {
        0 => Dial::Welcomes,
        _ => Dial::Dead,
    })
    .await;
    let leader_addr = leader.address;
    let mut standby = Replica::start(move |turn| {
        if turn < 3 {
            Dial::Names(leader_addr)
        } else {
            Dial::Welcomes
        }
    })
    .await;
    let addresses = format!("{},{}", leader.address, standby.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);

    leader.dial().await;
    let session = leader.session().await;
    settled(&keeper).await;
    time::advance(Duration::from_secs(60)).await;
    let lost = Instant::now();
    session.send(Ok(ending("14"))).unwrap();

    let welcomed = standby.watch().await;
    let expected = Duration::from_millis(1_750) + QUICK_RETRY + part_of("test-gateway");
    assert_eq!(
        welcomed.duration_since(lost),
        expected,
        "retries stay on standby without burning dials on the failed leader"
    );
    assert_eq!(
        leader.dial().await.duration_since(lost),
        FIRST_RETRY,
        "at most one redirect probe dial to the dead leader starts the cooldown"
    );
    assert!(
        leader.dials.try_recv().is_err(),
        "failed leader is not redialed while in cooldown"
    );
    assert!(
        hearing
            .skipped()
            .iter()
            .any(|addr| addr == &leader_addr.to_string()),
        "cooldown-filtered redirect logs skipped target: {:?}",
        hearing.skipped()
    );
    let _standby_session = standby.session().await;
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_healthy_leader_reconnects_through_redirect_after_a_session_drop() {
    let hearing = Hearing::start();
    let mut leader = Replica::start(|_| Dial::Welcomes).await;
    let leader_addr = leader.address;
    let standby = Replica::start(move |_| Dial::Names(leader_addr)).await;
    let addresses = format!("{},{}", leader.address, standby.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);

    leader.dial().await;
    let session = leader.session().await;
    leader.watch().await;
    settled(&keeper).await;
    time::advance(Duration::from_secs(60)).await;
    let lost = Instant::now();
    session.send(Ok(ending("14"))).unwrap();

    let resumed = leader.watch().await;
    assert_eq!(
        resumed.duration_since(lost),
        FIRST_RETRY,
        "healthy leader reconnects via standby redirect instead of waiting out cooldown"
    );
    let _next = leader.session().await;
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_session_ending_before_watch_progress_keeps_unrelated_failed_peers_in_cooldown() {
    let hearing = Hearing::start();
    let mut dead = Replica::start(|_| Dial::Dead).await;
    let mut leader = Replica::watched(
        |_| Dial::Welcomes,
        |turn| {
            if turn == 0 {
                quiet()
            } else {
                grpc([snapshot(7, true)], "")
            }
        },
    )
    .await;
    let addresses = format!("{},{}", dead.address, leader.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);

    let t0 = dead.dial().await;
    let first = leader.session().await;
    leader.watch().await;
    first.send(Ok(ending("14"))).unwrap();

    assert_eq!(
        leader.watch().await - t0,
        FIRST_RETRY * 3,
        "retry stays on leader and skips dead peer until watch makes progress"
    );
    settled(&keeper).await;
    assert!(
        dead.dials.try_recv().is_err(),
        "dead peer is not redialed after a session ends before watch progress"
    );
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_welcomed_session_not_leader_follows_a_recently_failed_peer_that_took_over() {
    let hearing = Hearing::start();
    let mut leader = Replica::start(|turn| match turn {
        0 => Dial::Dead,
        _ => Dial::Welcomes,
    })
    .await;
    let mut handed_over = Replica::watched(|_| Dial::Welcomes, |_| quiet()).await;
    let addresses = format!("{},{}", leader.address, handed_over.address);
    let settings = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(settings);

    leader.dial().await;
    let session = handed_over.session().await;
    let opened = handed_over.watch().await;
    let frame = http_body::Frame::data(framed([not_leader(leader.address)]));
    session.send(Ok(frame)).unwrap();

    assert_eq!(
        leader.watch().await,
        opened,
        "a welcomed session's NotLeader names a newer-term leader and is followed at once"
    );
    settled(&keeper).await;
    keeper.stop().await;
}

#[tokio::test(start_paused = true)]
async fn all_failed_and_single_endpoint_lists_recover_with_backoff() {
    let hearing = Hearing::start();
    let mut first = Replica::start(|turn| if turn < 2 { Dial::Dead } else { Dial::Welcomes }).await;
    let mut second = Replica::start(|turn| match turn {
        0 => Dial::Dead,
        _ => Dial::Welcomes,
    })
    .await;
    let addresses = format!("{},{}", first.address, second.address);
    let multi = WorkerFollowerSettings::of(addresses, None, "test-gateway".to_owned());
    let keeper = hearing.keeping(multi);

    let t0 = first.dial().await;
    assert_eq!(second.dial().await - t0, FIRST_RETRY);
    assert_eq!(first.dial().await - t0, FIRST_RETRY * 3);
    assert_eq!(second.watch().await - t0, FIRST_RETRY * 7);
    settled(&keeper).await;
    keeper.stop().await;

    let mut only = Replica::start(|turn| if turn < 2 { Dial::Dead } else { Dial::Welcomes }).await;
    let single = hearing.keeping(settings(only.address));
    let s0 = only.dial().await;
    assert_eq!(only.dial().await - s0, FIRST_RETRY);
    assert_eq!(only.watch().await - s0, FIRST_RETRY * 3);
    settled(&single).await;
    single.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_failed_redirect_is_followed_again_after_the_cooldown_expires() {
    let hearing = Hearing::start();
    let mut leader = Replica::start(|turn| match turn {
        0 => Dial::Dead,
        _ => Dial::Welcomes,
    })
    .await;
    let leader_addr = leader.address;
    let standby = Replica::start(move |_| Dial::Names(leader_addr)).await;
    let keeper = hearing.keeping(settings(standby.address));

    let first_dead = leader.dial().await;
    let recovered = leader.watch().await.duration_since(first_dead);
    assert!(
        (FAILED_COOLDOWN..FAILED_COOLDOWN + QUICK_RETRY).contains(&recovered),
        "the redirect is followed again within one quick retry of the cooldown's end: {recovered:?}"
    );
    settled(&keeper).await;
    keeper.stop().await;
}

async fn advance_to_retry(retries: &mut mpsc::UnboundedReceiver<RetryEvent>) -> RetryEvent {
    for _ in 0..20 {
        if let Ok(event) = retries.try_recv() {
            return event;
        }
        time::advance(Duration::from_millis(500)).await;
        for _ in 0..5 {
            tokio::task::yield_now().await;
        }
    }
    panic!("dial did not time out within 10s of virtual time");
}

#[tokio::test(start_paused = true)]
async fn two_entry_slow_leader_recovery_after_short_dial_timeout_uses_answer_wait() {
    install_crypto_provider();
    let dir = tempfile::tempdir().unwrap();
    let ca_path = dir.path().join("ca.pem");
    let authority = Authority::mint("controller-ca");
    std::fs::write(&ca_path, &authority.pem).unwrap();
    let (server, server_key) = authority.issue("controller");
    let server_tls = ServerTlsConfig::new().identity(Identity::from_pem(server, server_key));

    let hung = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let hung_addr = hung.local_addr().unwrap();
    let standby_socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
    let standby_addr = standby_socket.local_addr().unwrap();
    let standby_hits = Arc::new(AtomicUsize::new(0));
    let routes = Router::new().fallback({
        let standby_hits = Arc::clone(&standby_hits);
        move |request: HttpRequest| {
            let standby_hits = Arc::clone(&standby_hits);
            async move {
                if request.uri().path().ends_with("/Leader") {
                    return grpc([leads()], "0");
                }
                assert!(request.uri().path().ends_with("/Session"));
                standby_hits.fetch_add(1, Relaxed);
                grpc([not_leader(hung_addr)], "9")
            }
        }
    });
    let mut served = Served::new();
    served.spawn(
        Server::builder()
            .tls_config(server_tls)
            .unwrap()
            .add_routes(Routes::from(routes))
            .serve_with_incoming(TcpIncoming::from(standby_socket).with_nodelay(Some(true))),
    );

    let tls = Tls::of(
        PemFile::of("--tls-ca-cert", ca_path.display().to_string()),
        None,
    );
    let (hearing, mut retries) = Hearing::recording_retries();
    let dial = WorkerFollowerSettings::of(
        format!("{hung_addr},{standby_addr}"),
        Some(tls),
        "gw".to_owned(),
    );
    let started = Instant::now();
    let keeper = hearing.keeping(dial);

    let _first = time::timeout(LONG, hung.accept()).await.unwrap().unwrap();
    let first_retry = advance_to_retry(&mut retries).await;
    assert_eq!(first_retry.address, hung_addr.to_string());
    assert!(
        first_retry
            .error
            .contains(&format!("no answer within {MULTI_DIAL_WAIT:?}: the dial")),
        "first rotation pick with healthy standby uses MULTI_DIAL_WAIT: {first_retry:?}"
    );
    assert_eq!(
        first_retry.at.duration_since(started),
        MULTI_DIAL_WAIT,
        "first dial times out at MULTI_DIAL_WAIT without real-time drift"
    );

    let deadline = first_retry.at + FAILED_COOLDOWN + QUICK_RETRY * 2;
    let mut skips = 0usize;
    let (second_at, _second) = loop {
        tokio::select! {
            biased;
            event = retries.recv() => {
                let event = event.expect("subscriber lives");
                assert_eq!(event.address, standby_addr.to_string());
                assert_eq!(
                    event.skipped.as_deref(),
                    Some(hung_addr.to_string().as_str()),
                    "standby redirect to cooling hung leader must be skipped: {event:?}"
                );
                skips += 1;
                assert!(
                    skips <= 5,
                    "the keeper never dials the hung leader again: {skips} skipped redirects"
                );
            }
            accepted = hung.accept() => {
                let (stream, _) = accepted.unwrap();
                break (Instant::now(), stream);
            }
            () = time::sleep_until(deadline) => {
                panic!(
                    "rotation did not dial hung leader within {:?} of first retry ({skips} skipped redirects)",
                    deadline.duration_since(first_retry.at)
                );
            }
        }
    };
    while let Ok(event) = retries.try_recv() {
        assert_eq!(event.address, standby_addr.to_string());
        assert_eq!(
            event.skipped.as_deref(),
            Some(hung_addr.to_string().as_str()),
            "standby redirect to cooling hung leader must be skipped: {event:?}"
        );
        skips += 1;
        assert!(
            skips <= 5,
            "the keeper never dials the hung leader again: {skips} skipped redirects"
        );
    }
    assert_eq!(
        skips, 5,
        "standby skips every redirect throughout the 5s cooldown with deterministic virtual time"
    );
    assert_eq!(standby_hits.load(Relaxed), 5);
    assert_eq!(
        second_at.duration_since(first_retry.at),
        FIRST_RETRY * 3 + QUICK_RETRY * 4 + part_of("gw"),
        "rotation returns to hung leader on the first wake after cooldown expires"
    );

    let second_retry = advance_to_retry(&mut retries).await;
    keeper.stop().await;

    assert_eq!(second_retry.address, hung_addr.to_string());
    assert!(
        second_retry
            .error
            .contains(&format!("no answer within {ANSWER_WAIT:?}: the dial")),
        "next rotation pick after short-dial timeout uses ANSWER_WAIT even with healthy standby: {second_retry:?}"
    );
    assert_eq!(
        second_retry.at.duration_since(second_at),
        ANSWER_WAIT,
        "upgraded rotation dial waits full ANSWER_WAIT"
    );
}
