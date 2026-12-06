//! The keeper's waits between two dials of its link: how long each is
//! behind a session's end and behind the keeper's start, the part of a
//! second a gateway takes from its name, and the leader a replica names.
//!
//! Each case of a keeper runs on a paused clock against a replica played by
//! hand. The clock moves by the keeper's own waits alone, so the time
//! between two dials is the wait the keeper took between them.

use std::{
    collections::VecDeque,
    net::{Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering::Relaxed},
        Arc,
    },
    time::Duration,
};

use axum::{extract::Request as HttpRequest, Router};
use parking_lot::Mutex;
use tokio::{
    net::TcpListener,
    sync::mpsc,
    time::{self, Instant},
};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tonic::{service::Routes, transport::Server};

use super::{
    ending, framed, grpc, held, keeping, leads, not_leader, quiet, settings, snapshot, welcome,
    Frames, Served,
};
use crate::{
    service::{
        proto,
        protocol::PRINCIPAL_ENTRY,
        worker_follower::{
            part_of, LinkKeeper, Waits, WorkerFollowerSettings, FIRST_RETRY, MAX_RETRY, QUICK_FOR,
            QUICK_RETRY,
        },
    },
    store::MemoryStore,
};

/// The longest a case waits for a dial, on the paused clock: far past
/// every wait of a keeper, so a dial that never comes fails its case with
/// a sentence.
const LONG: Duration = Duration::from_secs(600);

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
    _served: Served,
}

impl Replica {
    /// Serves until it is dropped. `dial` says what each dial meets, by
    /// its turn.
    async fn start(dial: fn(usize) -> Dial) -> Self {
        let socket = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let address = socket.local_addr().unwrap();
        let (stamped, dials) = mpsc::unbounded_channel();
        let (named, names) = mpsc::unbounded_channel();
        let (opened, sessions) = mpsc::unbounded_channel();
        let (accepted, incoming) = mpsc::unbounded_channel();
        // What the hello of each connection the server holds is answered,
        // in the order of the accepts: a keeper dials one at a time.
        let answers = Arc::new(Mutex::new(VecDeque::new()));
        let mut served = Served::new();
        let queued = Arc::clone(&answers);
        served.spawn(async move {
            // The dials so far, and the instant of the last one.
            let (mut turns, mut last) = (0, None);
            while let Ok((stream, _)) = socket.accept().await {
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
            let (named, opened) = (named.clone(), opened.clone());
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
                // The first watch brings the watcher to a place: the wait
                // starts again at its first length there.
                match watches.fetch_add(1, Relaxed) {
                    0 => grpc([snapshot(7, true)], ""),
                    _ => quiet(),
                }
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
}

/// The instant of the dial that the doubling alone makes fourth behind a
/// session's end: a quarter second, a half, one and two.
const DOUBLED_FOURTH: Duration = Duration::from_millis(3_750);

/// A keeper of the cases' gateway at `replica`, whose first session stood a
/// minute when its replica said that it does not lead, naming nobody: the
/// keeper, and the instant of that word. The minute is far past the quick
/// time that the keeper's own start began.
async fn told_after_a_minute(replica: &mut Replica) -> (LinkKeeper, Instant) {
    let (keeper, _) = keeping(settings(replica.address), &Arc::new(MemoryStore::new()));
    replica.dial().await;
    let session = replica.session().await;
    time::sleep(Duration::from_secs(60)).await;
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
    let mut replica = Replica::start(|turn| match turn {
        0 | 6 => Dial::Welcomes,
        5 => Dial::Dead,
        _ => Dial::Refuses,
    })
    .await;
    let (keeper, word) = told_after_a_minute(&mut replica).await;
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
    let mut replica = Replica::start(|turn| match turn {
        0 | 5 => Dial::Welcomes,
        _ => Dial::Dead,
    })
    .await;
    let (keeper, word) = told_after_a_minute(&mut replica).await;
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
    let mut replica = Replica::start(|_| Dial::Dead).await;
    let (keeper, _) = keeping(settings(replica.address), &Arc::new(MemoryStore::new()));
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

/// Two gateways of two names that lose their controller at one instant
/// dial it at one instant three times more, as the doubling alone has
/// them, and at two instants from their fourth dial on: each waits its own
/// part of a second longer there, once. A part is under a second. Both
/// keepers start at one instant against a replica that does not lead.
#[tokio::test(start_paused = true)]
async fn two_gateways_of_two_names_dial_at_two_instants_from_their_fourth_dial() {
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
        keeping(named, &Arc::new(MemoryStore::new())).0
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

/// A leader that a replica names is dialed at once, behind a session that
/// stood too: no wait and no part of a second stand ahead of that dial.
/// The leader's session ends with no word at once: the keeper then waits a
/// quarter second, as the doubling alone has it, and dials the replica its
/// settings name.
#[tokio::test(start_paused = true)]
async fn a_named_leader_is_dialed_at_once_behind_a_session_that_stood() {
    let mut seed = Replica::start(|_| Dial::Welcomes).await;
    let mut leader = Replica::start(|_| Dial::Welcomes).await;
    let (keeper, _) = keeping(settings(seed.address), &Arc::new(MemoryStore::new()));
    seed.dial().await;
    let session = seed.session().await;
    time::sleep(Duration::from_secs(60)).await;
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
