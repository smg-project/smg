//! The cases of a host's one call for a request under a controller
//! ([`InProcess::place_asked`], then [`Asked::place`]): a single request
//! asked over the host's link, and placed on the host's own worker object.
//! Each case states its request once for each half, as a host does.

use std::{future::Future, pin::pin, task::Poll};

use smg_worker::registry::WorkerRegistry;
use tokio::time::timeout;
use tokio_stream::StreamExt as _;

use super::*;
use crate::{
    engine::{decision_engine::TokenKey, view::WireModes},
    service::{
        client::{
            tests::{poll, Peer},
            Link,
        },
        proto::{
            self, completed::Class, decide_answer::Answer, decision::Outcome as Told,
            gateway_frame::Frame, released::Reason,
        },
    },
    store::{MemoryStore, Reachability, Registrant, WorkerFacts},
    tracking::lease::TransportClass,
    worker_host::{Members, Objects},
};

/// The id each case's request states: one byte, as the peer answers it.
const ID: &str = "\u{1}";
/// The wait each case states for its controller's answer.
const WAIT: Duration = Duration::from_millis(200);
/// How long a case waits for what must come.
const PATIENCE: Duration = Duration::from_secs(20);
/// The lease each answer of a pick carries.
const LEASE: u64 = 73;

/// A host under a controller: its engine, its link, the holder of its
/// worker objects with the rows a watch told it, and its list of them.
struct Host {
    engine: &'static InProcess,
    link: Link,
    objects: Objects<Members>,
    /// Each row's id, in the list's order.
    rows: Vec<WorkerId>,
    workers: Arc<[Arc<dyn Worker>]>,
    list: PublishedList,
}

impl Host {
    /// A host of `engine` over `workers` rows, each laid through the holder
    /// and ready, on `peer`'s link.
    fn of(engine: InProcess, workers: usize, peer: &Peer) -> Self {
        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let row = |at: usize| {
            let key = format!("http://worker-{at}:8000");
            let stated = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                wire_modes: WireModes::HTTP,
                reachable_from: Reachability::Any,
                ..WorkerFacts::default()
            };
            let written = objects.upsert(&store, stated, Registrant::Control);
            written.expect("the store takes the write").id()
        };
        let rows: Vec<WorkerId> = (0..workers).map(row).collect();
        let object = |row: &WorkerId| {
            let id = objects.object(*row).expect("the row's object");
            let worker = objects.registry().get(&id).expect("it stands");
            worker.set_status(WorkerStatus::Ready);
            worker
        };
        let workers: Arc<[Arc<dyn Worker>]> = rows.iter().map(object).collect();
        Self {
            engine: hosted(engine),
            link: peer.link.clone(),
            list: PublishedList::new(Arc::clone(&workers)),
            objects,
            rows,
            workers,
        }
    }

    /// A host that decides by turns where it decides itself.
    fn new(workers: usize, peer: &Peer) -> Self {
        Self::of(preset("round_robin"), workers, peer)
    }

    /// The host's request, as it states it for each half of its call.
    fn request(&self) -> PlaceRequest<'_> {
        PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(self.list.lent()))
        }
    }

    /// The first half for `request`: what a handler awaits. The value
    /// crosses threads, and borrows nothing of the request.
    fn ask(&self, request: &PlaceRequest<'_>) -> impl Future<Output = Asked<'_, Members>> + Send {
        self.engine
            .place_asked(&self.link, &self.objects, request, WAIT)
    }

    /// The first half for `request` with `told` for its answer: the frame
    /// the controller read, and the answer as the host holds it.
    async fn asked(
        &self,
        peer: &mut Peer,
        request: &PlaceRequest<'_>,
        told: Answer,
    ) -> (proto::RequestFacts, Asked<'_, Members>) {
        let ask = self.ask(request);
        let answers = async {
            let sent = peer.requests.next().await.expect("an ask went out");
            assert_eq!(sent.request_id, ID.as_bytes());
            peer.answer(1, self.link.term_floor(), told);
            sent.facts.expect("the request's facts")
        };
        let both = async { tokio::join!(ask, answers) };
        let (asked, facts) = timeout(PATIENCE, both).await.expect("an answer came back");
        (facts, asked)
    }

    /// The frame of `request`'s ask, which is given no answer.
    fn frame(&self, peer: &mut Peer, request: &PlaceRequest<'_>) -> proto::DecideRequest {
        assert!(poll(pin!(self.ask(request))).is_pending(), "the ask waits");
        let sent = poll(pin!(peer.requests.next()));
        let Poll::Ready(Some(sent)) = sent else {
            panic!("an ask went out");
        };
        sent
    }

    /// Whether `placement` is the host's own engine's: by its turns, with
    /// nothing owed, on a worker of its list that is ready.
    fn decided_itself(&self, placement: &Placement<'_>) -> bool {
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        placement.profile == "round_robin"
            && !placement.owes_events()
            && self.workers.iter().any(listed)
            && ready(placement.worker.as_ref())
    }
}

/// A pick of the workers `rows` name, best first, under one lease.
fn pick_of(rows: &[WorkerId]) -> Answer {
    let target = |row: &WorkerId| proto::Target {
        id: row.0,
        dp_rank: 0,
        pair: None,
    };
    Answer::Decision(proto::Decision {
        leases: vec![proto::Lease {
            id: LEASE,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            dispatch_ttl_ms: 70,
            ..proto::Lease::default()
        }],
        outcome: Some(Told::Pick(proto::Pick {
            targets: rows.iter().map(target).collect(),
        })),
        trace: None,
    })
}

/// The next report the link sends its controller.
async fn report(peer: &mut Peer) -> Frame {
    let next = timeout(PATIENCE, peer.reports.next()).await;
    let report = next.expect("a report was queued");
    report.and_then(|report| report.frame).expect("a frame")
}

/// Whether the link owes its controller no further report.
fn silent(peer: &mut Peer) -> bool {
    poll(pin!(peer.reports.next())).is_pending()
}

/// The release of the answer's lease under `reason`.
fn released(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Single.into(),
    })
}

/// A controller's pick is placed on the host's own object of the worker
/// it names by its record: the frame states the wait as the controller's
/// time, the placement is of no profile of the host's, names its worker by
/// the host's own id, and what the host says of the request rides the link
/// under the record's id.
#[tokio::test(start_paused = true)]
async fn a_controllers_pick_is_placed_on_the_hosts_own_object() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let told = pick_of(&[host.rows[1], host.rows[2]]);
    let (facts, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert_eq!(
        (facts.model.as_str(), facts.budget_micros),
        (MODEL, 200_000)
    );

    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert_eq!(placement.id(), worker_id(host.workers[1].as_ref()));
    assert_ne!(placement.id(), host.rows[1], "no record's id");
    assert_eq!(
        (placement.profile, placement.owes_events()),
        ("controller", true)
    );
    assert!(placement.decode.is_none() && placement.routing_key.is_none());
    assert!(silent(&mut peer), "a placement says nothing by itself");

    placement.sent(Side::Single);
    let ended = Outcome::reported(200, TransportClass::Ok);
    placement.ended(Side::Single, ended);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch comes first");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 0));
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the end comes behind it");
    };
    assert_eq!(
        (end.lease_id, end.served, end.status, end.class),
        (LEASE, host.rows[1].0, 200, Class::Ok.into())
    );
    drop(placement);
    assert!(silent(&mut peer), "an ended request owes nothing");
}

/// A side its host keeps of a controller's placement reports its end to
/// the controller: the controller takes the end of every lease it issued,
/// so the side's handle carries the outcome, and no end of class cancelled
/// is said in its place at the side's drop.
#[tokio::test(start_paused = true)]
async fn a_side_of_a_controllers_placement_reports_its_end() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let told = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let placement = asked.place(&host.request()).expect("a placement");
    let (mut side, decode) = placement.kept().sides();
    assert!(decode.is_none(), "a single request has one side");
    let end = side.side_end();
    assert!(!end.is_empty(), "the controller hears the side's end");
    side.sent();
    end.reported(Outcome::reported(502, TransportClass::ServerError));
    drop((side, end));
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch comes first");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 0));
    let Frame::Completed(said) = report(&mut peer).await else {
        panic!("the end comes behind it");
    };
    assert_eq!(
        (said.served, said.status, said.class),
        (host.rows[1].0, 502, Class::ServerError.into())
    );
    assert!(silent(&mut peer));
}

/// The ask crosses threads and outlives the request it was made of: a
/// host states its request, awaits, and states it again.
#[tokio::test(start_paused = true)]
async fn an_ask_holds_nothing_of_its_request() {
    fn crosses_threads<T: Send>(value: T) -> T {
        value
    }
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let ask = {
        let headers = HeaderMap::new();
        let admits = |_: &dyn Worker| true;
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&admits),
            ..host.request()
        };
        crosses_threads(host.ask(&request))
    };
    let answers = async {
        peer.requests.next().await.expect("an ask went out");
        peer.answer(1, host.link.term_floor(), pick_of(&[host.rows[0]]));
    };
    let both = async { tokio::join!(ask, answers) };
    let (asked, ()) = timeout(PATIENCE, both).await.expect("an answer came back");
    let asked = crosses_threads(asked);
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[0]));
}

/// A target is read against the request stated again. One whose worker
/// left the list across the wait is passed over, and so is one that is not
/// ready: the next that holds is taken, and the dispatch names it. The
/// route's rule is asked of a worker of the list that is ready, and of no
/// other.
#[tokio::test(start_paused = true)]
async fn a_target_that_does_not_hold_is_passed_over() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(4, &peer);
    let told = pick_of(&[host.rows[0], host.rows[1], host.rows[2], host.rows[3]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;

    // The list as it stands now: its first worker left across the wait.
    let now = PublishedList::new(host.workers[1..].iter().cloned().collect());
    trip(&host.workers[1]);
    let asked_of = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked_of.borrow_mut().push(worker.url().to_owned());
        worker.url() != host.workers[2].url()
    };
    let again = PlaceRequest {
        request_id: Some(ID),
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(now.lent()))
    };
    let mut placement = asked.place(&again).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[3]));
    let urls = |at: &[usize]| -> Vec<String> {
        let url = |at: &usize| host.workers[*at].url().to_owned();
        at.iter().map(url).collect()
    };
    assert_eq!(*asked_of.borrow(), urls(&[2, 3]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("a dispatch");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 3));
}

/// An answer none of whose targets holds is given up as a commit that
/// failed, and the host's engine decides the request: a row the watch has
/// not told, a worker that is not ready and one the route's rule refuses
/// hold for nothing. The host's own placement says nothing to the
/// controller.
#[tokio::test(start_paused = true)]
async fn an_answer_no_target_of_which_holds_is_given_up_and_the_host_decides() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(4, &peer);
    let told = pick_of(&[WorkerId(999), host.rows[0], host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    trip(&host.workers[0]);
    let admits = |worker: &dyn Worker| worker.url() != host.workers[1].url();
    let again = PlaceRequest {
        admits: Some(&admits),
        ..host.request()
    };
    let mut placement = asked.place(&again).expect("the host's own placement");
    assert!(host.decided_itself(&placement));
    let taken = |at: usize| Arc::ptr_eq(&placement.worker, &host.workers[at]);
    assert!(taken(2) || taken(3), "a worker the rule takes");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    placement.sent(Side::Single);
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(silent(&mut peer));
}

/// A controller's shed is the request's answer, under its reason and its
/// retry hint, and its queue too: the host's engine decides neither.
#[tokio::test(start_paused = true)]
async fn a_controllers_shed_is_the_requests_answer() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        retry_after_secs: 3,
        ..proto::Shed::default()
    };
    let told = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let answer = Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: "controller",
        retry_after_secs: 3,
        side: None,
    };
    assert_eq!(asked.place(&host.request()).err(), Some(answer));

    let told = Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue::default())),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert_eq!(asked.place(&host.request()).err(), Some(Unplaced::Queued));
    assert!(silent(&mut peer), "neither answer holds a lease");
}

/// Where the controller gives no answer, the host's engine decides the
/// request: the controller says it is busy, no answer comes within the
/// wait, the wait is zero, the request states items over one list or is a
/// pair's, or no session stands. A request the call does not ask is sent
/// nothing of.
#[tokio::test(start_paused = true)]
async fn the_host_decides_where_its_controller_gives_no_answer() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));

    // No answer within the wait: the link's own bound ends the ask.
    let late = timeout(PATIENCE, host.ask(&host.request()));
    let asked = late.await.expect("the wait ends the ask");
    assert!(poll(pin!(peer.requests.next())).is_ready(), "it was sent");
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));

    let unsent = |peer: &mut Peer| poll(pin!(peer.requests.next())).is_pending();
    let no_wait =
        host.engine
            .place_asked(&host.link, &host.objects, &host.request(), Duration::ZERO);
    let placement = no_wait.await.place(&host.request());
    assert!(host.decided_itself(&placement.expect("a placement")));
    assert!(unsent(&mut peer), "a request with no time is not sent");

    // A request the engine's own call declines is its to decline.
    let keys = [Identity::NONE];
    let with_items = PlaceRequest {
        encode: Some(EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        }),
        ..host.request()
    };
    let asked = host.ask(&with_items).await;
    assert!(unsent(&mut peer), "items over one list are not asked");
    let declined = host.engine.place(&with_items).err();
    assert!(declined.is_some());
    assert_eq!(asked.place(&with_items).err(), declined);

    let classes = PartnerClasses::number(3, [&[0_u32, 1, 2][..]; 3]);
    let pair = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair_of(&host.list, &classes)))
    };
    let asked = host.ask(&pair).await;
    assert!(unsent(&mut peer), "a pair is not asked");
    let own = host.engine.place(&pair).map(|placed| placed.profile);
    assert_eq!(asked.place(&pair).map(|placed| placed.profile), own);

    assert!(silent(&mut peer), "no answer was held");
    peer.end_session().await;
    let asked = host.ask(&host.request()).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));
}

/// An answer dropped unplaced gives its lease up, as a guard dropped with
/// a report owed does.
#[tokio::test(start_paused = true)]
async fn an_answer_dropped_unplaced_gives_its_lease_up() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let told = pick_of(&[host.rows[0]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert!(silent(&mut peer));
    drop(asked);
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    assert!(silent(&mut peer));
}

/// A prompt's entry that names no key: the request states one.
struct Unnamed;

impl PromptEntry for Unnamed {
    fn token_key(&self, _: usize) -> Option<TokenKey<'_>> {
        None
    }
}

/// The frame states the request as a controller reads it. The workers it
/// tried cross by their records' ids, and one the holder knows no record
/// of by nothing. The prompt's blocks are hashed into the frame, whatever
/// entry the request states for a tree its host lends. The ask goes under
/// the request's own id, else under the id its host states for it, else
/// under the value of the header its host names, else under a number of
/// the call's own; an id longer than a frame carries goes as its
/// fingerprint, and the longest one a frame carries as it is. A wait past
/// the range of the frame's field states the field's longest time.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_request_as_a_controller_reads_it() {
    let mut peer = Peer::new(9);
    peer.read_hello().await;
    let host = Host::of(preset("cache_aware"), 3, &peer);
    let tokens = (0..600).collect::<Vec<u32>>();
    let tried = [worker_id(host.workers[2].as_ref()), WorkerId(5)];
    let retried = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tokens),
            entry: Some(&Unnamed),
            ..Prompt::NONE
        },
        attempt: 1,
        tried: &tried,
        ..host.request()
    };
    let sent = host.frame(&mut peer, &retried);
    let facts = sent.facts.expect("the request's facts");
    assert_eq!((facts.attempt, facts.tried), (1, vec![host.rows[2].0]));
    assert!(!facts.block_hashes.is_empty(), "hashed at the making");
    assert_eq!(sent.named_worker, None);
    let excluded = sent.constraints.map(|stated| stated.excluded);
    assert_eq!(excluded, Some(Vec::new()));

    let unnamed = || PlaceRequest {
        request_id: None,
        ..host.request()
    };
    let explained = PlaceRequest {
        explain_id: Some("the host's name"),
        ..unnamed()
    };
    let sent = host.frame(&mut peer, &explained);
    assert_eq!(sent.request_id, b"the host's name");
    let headers = [("x-request-id", "a header's value")];
    let by_header = PlaceRequest {
        headers: &headers,
        explain_id_header: Some("x-request-id"),
        ..unnamed()
    };
    let sent = host.frame(&mut peer, &by_header);
    assert_eq!(sent.request_id, b"a header's value");

    let (first, second) = (
        host.frame(&mut peer, &unnamed()),
        host.frame(&mut peer, &unnamed()),
    );
    assert_eq!((first.request_id.len(), second.request_id.len()), (8, 8));
    assert_ne!(first.request_id, second.request_id, "a number an ask");

    let long = "r".repeat(300);
    let over = PlaceRequest {
        request_id: Some(&long),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &over);
    assert_eq!(sent.request_id, fingerprint(long.as_bytes()).to_be_bytes());
    // The longest id a frame carries goes as it is.
    let whole = PlaceRequest {
        request_id: Some(&long[..256]),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &whole);
    assert_eq!(sent.request_id, long.as_bytes()[..256]);

    // A wait past the field's range states the longest time the field holds.
    let days = Duration::from_secs(86_400);
    let patient = PlaceRequest {
        request_id: Some("\u{3}"),
        ..host.request()
    };
    let ask = host
        .engine
        .place_asked(&host.link, &host.objects, &patient, days);
    assert!(poll(pin!(ask)).is_pending(), "the ask waits");
    let Poll::Ready(Some(sent)) = poll(pin!(peer.requests.next())) else {
        panic!("an ask went out");
    };
    assert_eq!(sent.facts.map(|facts| facts.budget_micros), Some(u32::MAX));
}

/// Under a document whose binding names a target source, as the stock
/// hash ring's does, the frame states the number the request names its
/// worker by.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_number_a_request_names_its_worker_by() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &peer);
    assert!(host.engine.spec().names_target());
    let headers = [(target::TARGET, "2")];
    let naming = PlaceRequest {
        headers: &headers,
        ..host.request()
    };
    assert_eq!(host.frame(&mut peer, &naming).named_worker, Some(2));
    // Under an id of its own: the first ask's stays taken while it waits.
    let unnamed = PlaceRequest {
        request_id: Some("\u{2}"),
        ..host.request()
    };
    assert_eq!(host.frame(&mut peer, &unnamed).named_worker, None);
}

/// While no session stands on the link, nothing of the request is made in
/// the first half: no header is read for it, and the host's engine makes
/// it once, in its own call.
#[tokio::test(start_paused = true)]
async fn nothing_of_a_request_is_made_while_no_session_stands() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &peer);
    let carried = [(target::TARGET, "1")];
    let standing = target::Counted::of(&carried);
    fn asked_with<'a>(host: &'a Host, headers: &'a dyn HeaderRead) -> PlaceRequest<'a> {
        PlaceRequest {
            headers,
            ..host.request()
        }
    }
    assert_eq!(
        host.frame(&mut peer, &asked_with(&host, &standing))
            .named_worker,
        Some(1)
    );
    assert!(
        standing.reads.get() > 0,
        "the request was made for its frame"
    );

    peer.end_session().await;
    let away = target::Counted::of(&carried);
    let asked = host.ask(&asked_with(&host, &away)).await;
    assert_eq!(away.reads.get(), 0, "nothing of the request was made");
    let placement = asked.place(&asked_with(&host, &away)).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert_eq!(placement.profile, "consistent_hashing");
    assert!(away.reads.get() > 0, "the host's own call made it");
}

/// A controller's placement names the routing value the host's document
/// derives for the request stated again, as the engine's own placement
/// does, and the frame stated that value's fingerprint to the controller.
#[tokio::test(start_paused = true)]
async fn a_controllers_placement_names_its_requests_routing_value() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(keyed(), 2, &peer);
    let told = pick_of(&[host.rows[1]]);
    let (facts, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert!(facts.session_key.is_some() && facts.session_key_from_rid);
    let placement = asked.place(&host.request()).expect("a placement");
    assert_eq!(
        (placement.profile, placement.routing_key),
        ("controller", Some(ID))
    );
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
}
