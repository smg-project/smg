//! The cases of a host's one call for a request under a controller
//! ([`InProcess::place_asked`], then [`Asked::place`]): a single request,
//! a pair and an encode request asked over the host's link, and placed on
//! the host's own worker objects. Each case states its request once for
//! each half, as a host does.

mod held;

use std::{future::Future, pin::pin, task::Poll};

use smg_worker::{identity::basic::WorkerLoadGuard, registry::WorkerRegistry};
use tokio::time::timeout;
use tokio_stream::StreamExt as _;

use super::*;
use crate::{
    engine::{
        decision_engine::{DecisionRefused, DecodeRefused, TokenKey},
        in_process::lists::WALKED,
        view::WireModes,
        EncoderFacts, IssuedSession,
    },
    service::{
        client::{
            tests::{poll, Peer},
            DecisionUnavailable as Unavailable, Error, Link,
        },
        proto::{
            self, busy::Reason as BusyReason, completed::Class, decide_answer::Answer,
            decision::Outcome as Told, gateway_frame::Frame, released::Reason,
        },
        protocol::gateway_id,
    },
    store::{EncodeHandoff, GatewayId, MemoryStore, Reachability, Registrant, WorkerFacts},
    tracking::{lease::TransportClass, Placed, PlacedPair, PlacementSide, Stated},
    worker_host::{Members, Objects},
};

mod held_lists;
mod profiles;

/// The id each case's request states: one byte, as the peer answers it.
const ID: &str = "\u{1}";
/// The wait each case states for its controller's answer.
const WAIT: Duration = Duration::from_millis(200);
/// How long a case waits for what must come.
const PATIENCE: Duration = Duration::from_secs(20);
/// The lease each answer of a pick carries.
const LEASE: u64 = 73;
/// The dispatch span that lease states: one no case outlives, since an
/// answer held past its span is not placed. The case of that states its
/// own.
const SPAN_MS: u32 = 60_000;

/// A host under a controller: its engine, its link, the holder of its
/// worker objects with the rows a watch told it, and its list of them.
struct Host {
    engine: &'static InProcess,
    link: Link,
    /// The store the holder's rows are written through.
    store: MemoryStore,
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
        Self::serving(engine, workers, peer, |_| vec![MODEL.to_owned()])
    }

    /// [`Self::of`] where the row at each place states the models `models`
    /// answers for it.
    fn serving(
        engine: InProcess,
        workers: usize,
        peer: &Peer,
        models: impl Fn(usize) -> Vec<String>,
    ) -> Self {
        let reach = |_| (WireModes::HTTP, Reachability::Any);
        Self::reached(engine, workers, peer, models, reach)
    }

    /// [`Self::serving`] where the row at each place states the wires and
    /// who dials it, as `reach` answers them for it.
    fn reached(
        engine: InProcess,
        workers: usize,
        peer: &Peer,
        models: impl Fn(usize) -> Vec<String>,
        reach: impl Fn(usize) -> (WireModes, Reachability),
    ) -> Self {
        Self::stating(engine, workers, peer, |at, stated| {
            stated.models = models(at);
            (stated.wire_modes, stated.reachable_from) = reach(at);
        })
    }

    /// [`Self::of`], with each row's facts as `state` leaves them ahead of
    /// the row's write: it is handed the row's place in the list.
    fn stating(
        engine: InProcess,
        workers: usize,
        peer: &Peer,
        state: impl Fn(usize, &mut WorkerFacts),
    ) -> Self {
        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let row = |at: usize| {
            let key = format!("http://worker-{at}:8000");
            let mut stated = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                wire_modes: WireModes::HTTP,
                reachable_from: Reachability::Any,
                ..WorkerFacts::default()
            };
            state(at, &mut stated);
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
            store,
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
        let (sent, asked) = self.asked_beside(peer, request, told, None).await;
        (sent.facts.expect("the request's facts"), asked)
    }

    /// [`Self::asked`] with where the answer puts an encode request's items
    /// beside it, and the whole frame the controller read.
    async fn asked_beside(
        &self,
        peer: &mut Peer,
        request: &PlaceRequest<'_>,
        told: Answer,
        beside: Option<proto::EncodePlaced>,
    ) -> (proto::DecideRequest, Asked<'_, Members>) {
        self.answered(peer, self.ask(request), told, beside).await
    }

    /// `ask` awaited beside the peer's answer to the frame it sends: `told`,
    /// with `beside` beside it. The frame, and what the ask answered.
    async fn answered<T>(
        &self,
        peer: &mut Peer,
        ask: impl Future<Output = T>,
        told: Answer,
        beside: Option<proto::EncodePlaced>,
    ) -> (proto::DecideRequest, T) {
        let answers = async {
            let sent = peer.requests.next().await.expect("an ask went out");
            // The peer answers an id of one byte.
            let [id] = sent.request_id[..] else {
                panic!("a case's request states an id of one byte");
            };
            peer.answer_beside(id, self.link.term_floor(), told, beside);
            sent
        };
        let both = async { tokio::join!(ask, answers) };
        let (answered, sent) = timeout(PATIENCE, both).await.expect("an answer came back");
        (sent, answered)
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

    /// Whether `placement` is the host's own engine's: by its turns, on a
    /// worker of its list that is ready. Its engine is owed nothing of it,
    /// and its controller its end where a session stands.
    fn decided_itself(&self, placement: &Placement<'_>) -> bool {
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        placement.profile == "round_robin"
            && placement.owes_events() == self.link.stands()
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
            dispatch_ttl_ms: SPAN_MS,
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

/// A target is placed on the object that the list lent to its request
/// holds for its record. The holder's entry is read first, by one lookup
/// of the record's id: where the list holds the entry's object, the
/// registry is asked nothing. Where it does not, the registry is asked by
/// the id that entry names, and the target holds by the object it lists.
///
/// Here another writer laid an object under the record's address, so the
/// two differ: a list lent ahead of that write holds the entry's, and one
/// lent behind it the registry's. So does a list lent in the instant of a
/// lay hold the object the lay replaces.
#[tokio::test(start_paused = true)]
async fn a_target_is_placed_on_the_object_its_list_holds() {
    for lends_own in [true, false] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let host = Host::new(1, &peer);
        let own = Arc::clone(&host.workers[0]);
        let other = ready_worker(own.url(), MODEL);
        let registry = host.objects.registry();
        registry.register_or_replace(Arc::clone(&other));
        let id = host.objects.object(host.rows[0]).expect("the row's object");
        let listed = registry.get(&id).expect("the registry lists one");
        assert!(Arc::ptr_eq(&listed, &other), "another writer's object");
        let held = host.objects.object_of(host.rows[0]).expect("the entry's");
        assert!(Arc::ptr_eq(&held, &own), "the entry's own stands");
        // As an engine holds each that picked it: ready, in its list.
        own.set_status(WorkerStatus::Ready);
        other.set_status(WorkerStatus::Ready);

        let lent = if lends_own { &own } else { &other };
        let list = PublishedList::new([Arc::clone(lent)].into());
        let request = PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
        };
        let told = pick_of(&[host.rows[0]]);
        let (_, asked) = host.asked(&mut peer, &request, told).await;
        let (placed, gave_up) = asked.place_saying(&request);
        let placement = placed.expect("a placement");
        assert_eq!((gave_up, placement.profile), (None, "controller"));
        assert!(Arc::ptr_eq(&placement.worker, lent), "the list's object");
    }
}

/// An answer none of whose targets holds is given up as a commit that
/// failed, and the host's engine decides the request: a row the watch has
/// not told, a worker that is not ready and one the route's rule refuses
/// hold for nothing. The call that says a word says that no target held.
/// The host's own placement says the controller no dispatch, and tells it
/// its end.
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
    let (placed, gave_up) = asked.place_saying(&again);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let mut placement = placed.expect("the host's own placement");
    assert!(host.decided_itself(&placement));
    let taken = |at: usize| Arc::ptr_eq(&placement.worker, &host.workers[at]);
    assert!(taken(2) || taken(3), "a worker the rule takes");
    let served = host.rows[if taken(2) { 2 } else { 3 }];
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    placement.sent(Side::Single);
    assert!(silent(&mut peer), "no dispatch is said");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(told_of(report(&mut peer).await).served, served.0);
    assert!(silent(&mut peer));
}

/// A request its host placed itself under a controller, under a document
/// where a count of sends is all that takes a lease's word: its placement
/// holds no lease, owes its send to the host's own count and its end to the
/// controller, one behind the pointer of the other. The send is counted
/// once and says the controller nothing. The end is told under an id of the
/// engine's count, as a place's is, and nothing is owed behind it.
#[tokio::test(start_paused = true)]
async fn a_request_its_host_placed_under_no_lease_counts_its_send_and_tells_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::of(preset("power_of_two"), 3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(placement.owes_events(), "its send and its end");
    // The engine's count stands one past the id the tell took.
    let next = host.engine.own_id().0;
    let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    let at = host.workers.iter().position(listed);
    let taken = placement.id();
    let counted = || unleased::counted(host.engine, taken).0[0];
    placement.sent(Side::Single);
    placement.sent(Side::Single);
    assert!(silent(&mut peer), "no dispatch is said");
    assert_eq!(counted(), 1, "the send is counted once");
    assert!(placement.owes_events(), "its end");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let told = told_of(report(&mut peer).await);
    assert_eq!(told.served, host.rows[at.expect("a listed worker")].0);
    assert_eq!(told.lease_id, next - 1, "one of the engine's count");
    assert!(!placement.owes_events(), "its end is told");
    assert_eq!(counted(), 1, "an end counts nothing more");
    assert!(silent(&mut peer));
}

/// A host leaves a placement's encoders in place, as the field's text
/// says: what such a placement owes rides their pointer. One line of a
/// host takes the field out, and what is owed goes with it. The placement
/// then answers that no event is owed, its send is not counted, and its
/// controller is told nothing: not at the send, not at the end, and not
/// where the value taken out is dropped.
#[tokio::test(start_paused = true)]
async fn a_placement_whose_encoders_were_taken_out_counts_no_send_and_tells_nothing() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::of(preset("power_of_two"), 3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(placement.owes_events(), "its send and its end");
    let taken = placement.id();
    let counted = || unleased::counted(host.engine, taken).0[0];
    let encoders = std::mem::take(&mut placement.encoders);
    assert!(encoders.workers().is_empty(), "it names no encoder");
    assert!(!placement.owes_events(), "what was owed left with it");
    placement.sent(Side::Single);
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert_eq!(counted(), 0, "the send is not counted");
    assert!(silent(&mut peer), "and its controller is told nothing");
    drop(encoders);
    assert_eq!(counted(), 0, "nor where the value is dropped");
    assert!(silent(&mut peer));
}

/// A side its host keeps of such a placement hands a handle on its end,
/// for the tell. An end reported through it with no send said counts the
/// send ahead of the end, as the placement's own end does, and the end is
/// told once the side and the handle are gone.
#[tokio::test(start_paused = true)]
async fn a_side_kept_under_no_lease_counts_its_send_at_its_reported_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::of(preset("power_of_two"), 3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let placement = asked.place(&host.request()).expect("a placement");
    let taken = placement.id();
    let counted = || unleased::counted(host.engine, taken).0[0];
    let (side, _) = placement.kept().sides();
    let end = side.side_end();
    assert!(!end.is_empty(), "a handle that reports");
    end.reported(Outcome::reported(502, TransportClass::ServerError));
    drop(side);
    drop(end);
    let told = told_of(report(&mut peer).await);
    assert_eq!(told.status, 502);
    assert_eq!(counted(), 1, "the send is counted ahead of its end");
    assert!(silent(&mut peer));
}

/// The completion a tell said, as its frame carries it.
fn told_of(frame: Frame) -> proto::Completed {
    let Frame::Completed(told) = frame else {
        panic!("a completion: {frame:?}");
    };
    told
}

/// A request its host placed itself under a controller tells that
/// controller its end: one completion a side, with no dispatch ahead of
/// it, that names the controller's row of the worker that served and
/// states the outcome its host said. The frame goes under an id of the
/// host's own, bit 63 and never 0, one a placement: one of the engine's
/// count where the placement holds no lease, and its lease's where the
/// host's engine issued one, so a pair tells both its sides under it. The
/// placement owes each end until it is told. Each side is told once, and
/// an encode side never. A request placed while no session stands tells
/// and owes nothing. Neither does one asked while none stood, though a
/// session stands where it is placed and at its end.
#[tokio::test(start_paused = true)]
async fn a_request_its_host_placed_tells_its_controller_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = || Answer::Busy(proto::Busy::default());
    let ok = || Outcome::reported(200, TransportClass::Ok);
    let ends = [
        (TransportClass::Ok, Class::Ok, 200),
        (TransportClass::ServerError, Class::ServerError, 503),
    ];
    for (class, said, status) in ends {
        let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
        let mut placement = asked.place(&host.request()).expect("a placement");
        assert!(host.decided_itself(&placement));
        // The engine's count stands one past the id the placement took.
        let next = host.engine.own_id().0;
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = host.workers.iter().position(listed);
        placement.sent(Side::Single);
        placement.ended(Side::Encode, ok());
        assert!(silent(&mut peer), "no dispatch, and no encode side's end");
        placement.ended(Side::Single, Outcome::reported(status, class));
        // The first word the controller hears of it.
        let told = told_of(report(&mut peer).await);
        assert_eq!(told.served, host.rows[at.expect("a listed worker")].0);
        let stated = (told.side, told.class, told.status);
        let single = i32::from(proto::Side::Single);
        assert_eq!(stated, (single, i32::from(said), u32::from(status)));
        assert_eq!(told.lease_id, next - 1, "one of the engine's count");
        assert_eq!(told.lease_id >> 63, 1, "an id of the host's own");
        assert!(!placement.owes_events(), "its end is told");
        placement.ended(Side::Single, ok());
        assert!(silent(&mut peer), "a side is told once");
    }

    // A pair under a lease: an encode request's placement always holds one.
    let pair = PairHost::of(encoding(), 2, 2, &peer);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let three = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let stated = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let before = pair.host.engine.own_id().0;
    let (_, asked) = pair
        .host
        .asked_beside(&mut peer, &stated, busy(), None)
        .await;
    let mut placement = asked.place(&stated).expect("the host's own placement");
    let after = pair.host.engine.own_id().0;
    let named = placement.encoders.workers().len();
    assert_eq!(named, 1, "the item's encoder stays named beside the tell");
    let decode = placement.decode.clone().expect("a pair's decode");
    let prefill = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).0, &placement.worker));
    let decode = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &decode));
    let rows = (
        pair.rows(prefill.expect("a listed prefill")).0,
        pair.rows(decode.expect("a listed decode")).1,
    );
    placement.ended(Side::Prefill, ok());
    placement.ended(Side::Decode, ok());
    let first = told_of(report(&mut peer).await);
    let second = told_of(report(&mut peer).await);
    assert_eq!((first.served, second.served), (rows.0 .0, rows.1 .0));
    let sides = (
        i32::from(proto::Side::Prefill),
        i32::from(proto::Side::Decode),
    );
    assert_eq!((first.side, second.side), sides);
    // The engine's count moved by the lease's one id: the tell took none.
    let ids = (first.lease_id, second.lease_id, after);
    assert_eq!(ids, (before + 1, before + 1, before + 2), "the lease's id");
    assert!(silent(&mut peer));

    // Asked while a session stood and placed while none does: nothing is
    // told or owed.
    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    peer.end_session().await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement), "nothing is owed");

    // Asked while no session stood: nothing is told or owed, though a
    // session stands where it is placed and at its end.
    let asked = host.ask(&host.request()).await;
    drop(peer.redial(1));
    peer.read_hello().await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    let owed = placement.owes_events();
    assert!(host.link.stands() && !owed, "asked while no session stood");
    placement.ended(Side::Single, ok());
    assert!(silent(&mut peer), "nothing is told");
}

/// The end of a worker the host's holder has no row for is told nobody:
/// its placement owes its controller nothing, and its host keeps no side
/// for it. Nothing is made for such a placement: no id of the engine's
/// count is drawn.
#[tokio::test(start_paused = true)]
async fn the_end_of_a_worker_with_no_row_is_told_nobody() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(1, &peer);
    let stranger = ready_worker("http://stranger:8000", MODEL);
    let strangers = PublishedList::new([stranger].into());
    let request = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(strangers.lent()))
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let before = host.engine.own_id().0;
    let mut placement = asked.place(&request).expect("a placement");
    assert_eq!(host.engine.own_id().0, before + 1, "no id is drawn");
    assert!(!placement.owes_events(), "no row names the worker");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(silent(&mut peer), "no row names the worker");
}

/// The end of an object the holder has laid another in the place of is
/// told nobody. A key's next life stands under the same address with a row
/// of its own, and a list lent before it still holds the old life's
/// object. Where the host's engine places that object, the row under its
/// address is the next life's: an end told under it would count on a
/// worker that never served the request. Such a placement owes its
/// controller nothing. The next life's own object tells under its row.
#[tokio::test(start_paused = true)]
async fn the_end_of_an_object_its_holder_replaced_is_told_nobody() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(1, &peer);
    let object = |row: WorkerId| {
        let id = host.objects.object(row).expect("the row's object");
        (host.objects.registry().get(&id).expect("it stands"), id)
    };
    // The key's next life: another row, and another object under the
    // address. The host's list still lends the first life's object.
    let (first, id) = object(host.rows[0]);
    let stood = host.objects.row_of(&id).expect("the first life's row");
    let next = WorkerFacts {
        incarnation: 2,
        ..stood.facts
    };
    let written = host.objects.upsert(&host.store, next, Registrant::Control);
    let row = written.expect("the store takes the write").id();
    let (second, _) = object(row);
    assert!(row != host.rows[0] && !Arc::ptr_eq(&first, &second));
    assert_eq!(first.url(), second.url(), "one address");
    // As an engine holds the first life's object that picked it just
    // ahead of that write: ready, in the list it was lent.
    first.set_status(WorkerStatus::Ready);
    second.set_status(WorkerStatus::Ready);
    let busy = || Answer::Busy(proto::Busy::default());
    let failed = || Outcome::reported(503, TransportClass::ServerError);
    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &first), "the list's object");
    assert!(!placement.owes_events(), "no row is the old object's");
    placement.ended(Side::Single, failed());
    assert!(silent(&mut peer), "the next life's row is told nothing");

    // A list that lends the next life's object: its end is told under its
    // own row.
    let standing = PublishedList::new([second].into());
    let request = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(standing.lent()))
    };
    let (_, asked) = host.asked(&mut peer, &request, busy()).await;
    let mut placement = asked.place(&request).expect("a placement");
    placement.ended(Side::Single, failed());
    assert_eq!(told_of(report(&mut peer).await).served, row.0);
}

/// A host's engine whose document places a pair, each side by turns.
fn paired() -> InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    engine_of(&document)
}

/// A host that keeps a value with each send takes the placement apart, and
/// its sides tell. The placement owes its controller each end, so its host
/// keeps its sides. Under no lease and under a document that takes no end,
/// a side shares the placement with the handles on its end, and the outcome
/// a handle reported is told once the side and its handles are gone. A side
/// that ends with nothing reported tells nothing. A pair with no lease
/// tells both its sides, under one id. Every call a host makes on a side
/// answers as it answers a side that owes nothing: a send says no dispatch,
/// and a decode asked again is refused by name with nothing asked.
#[tokio::test(start_paused = true)]
async fn the_sides_of_a_request_its_host_placed_tell_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = || Answer::Busy(proto::Busy::default());
    let failed = || Outcome::reported(503, TransportClass::ServerError);
    for reported in [true, false] {
        let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
        let placement = asked.place(&host.request()).expect("a placement");
        assert!(host.decided_itself(&placement), "its host keeps the side");
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        let at = host.workers.iter().position(listed);
        let (mut side, _) = placement.kept().sides();
        side.sent();
        let end = side.side_end();
        assert!(!end.is_empty(), "a handle that reports");
        if reported {
            end.reported(failed());
        }
        drop(side);
        assert!(silent(&mut peer), "a handle on the end stands");
        drop(end);
        if reported {
            let told = told_of(report(&mut peer).await);
            let stated = (told.served, told.side, told.status);
            let row = host.rows[at.expect("a listed worker")].0;
            assert_eq!(stated, (row, i32::from(proto::Side::Single), 503));
        }
        assert!(silent(&mut peer), "one tell, and none with no outcome");
    }

    let pair = PairHost::of(paired(), 2, 0, &peer);
    let request = PairHost::request(ID, pair.lists(&Open));
    let (_, asked) = pair.host.asked(&mut peer, &request, busy()).await;
    let placement = asked.place(&request).expect("the host's own placement");
    assert!(pair.host.link.stands() && placement.owes_events());
    let decode = placement.decode.clone().expect("a pair's decode");
    let prefill = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).0, &placement.worker));
    let decode = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &decode));
    let rows = (
        pair.rows(prefill.expect("a listed prefill")).0,
        pair.rows(decode.expect("a listed decode")).1,
    );
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    assert_eq!((prefill.profile(), decode.profile()), ("prefill", "decode"));
    prefill.sent();
    decode.sent();
    let unchosen = Some(out_of_turn(DecodeRefused::NotChosen));
    assert!(!decode.decode_chosen() && !prefill.decode_chosen());
    assert_eq!(decode.decode_again(&request).err(), unchosen);
    let ask = decode.decode_asked(&pair.host.objects, &request, WAIT);
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    assert_eq!(decode.decode_placed(unasked, &request).err(), unchosen);
    assert!(silent(&mut peer), "no dispatch, and no ask");
    let ends = (prefill.side_end(), decode.side_end());
    assert!(
        !ends.0.is_empty() && !ends.1.is_empty(),
        "handles that report"
    );
    ends.0.reported(failed());
    ends.1.reported(Outcome::reported(200, TransportClass::Ok));
    drop((prefill, ends.0));
    let first = told_of(report(&mut peer).await);
    drop((decode, ends.1));
    let second = told_of(report(&mut peer).await);
    assert_eq!((first.served, first.status), (rows.0 .0, 503));
    assert_eq!((second.served, second.status), (rows.1 .0, 200));
    let sides = (
        i32::from(proto::Side::Prefill),
        i32::from(proto::Side::Decode),
    );
    assert_eq!((first.side, second.side), sides);
    assert_eq!(first.lease_id, second.lease_id, "one id a placement");
    assert!(silent(&mut peer));
}

/// A decode the host's own engine takes again behind its prefill's answer
/// is told under its own row where the decode call's two halves took it:
/// the second half reads the row of the decode taken, which is not the
/// first decision's here. The placement's own call reads no row, and
/// nothing is told of the decode it took. The prefill's end is told as
/// before, and a first decision's decode that is sent as it stood is told
/// under its row. A host that keeps the placement's sides asks the two
/// halves of the pair's decode side: the decode it takes is told under its
/// own row too, by the outcome its side's handle reported.
#[tokio::test(start_paused = true)]
async fn a_decode_its_hosts_engine_took_by_the_two_halves_is_told_under_its_row() {
    let ok = || Outcome::reported(200, TransportClass::Ok);
    for road in ["its own call", "two halves", "the first decode"] {
        let mut peer = Peer::speaking(4, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let busy = Answer::Busy(proto::Busy::default());
        let (_, asked) = host.asked(&mut peer, &request, busy).await;
        let mut placement = asked.place(&request).expect("the host's own placement");
        assert!(placement.decode_chosen(), "a decode that stands chosen");
        let first = placement
            .decode
            .clone()
            .expect("the first decision's decode");
        placement.sent(Side::Prefill);
        match road {
            "its own call" => placement.decode_again(&request).expect("a decode"),
            "two halves" => {
                // The first decode takes no request now: the engine takes
                // the other one.
                trip(&first);
                let ask = placement.decode_asked(&host.objects, &request, WAIT);
                let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
                let taken = placement.decode_placed(unasked, &request);
                taken.expect("the engine's own decode");
            }
            _ => {}
        }
        let sent = placement.decode.clone().expect("the decode it goes to");
        placement.sent(Side::Decode);
        placement.ended(Side::Prefill, ok());
        placement.ended(Side::Decode, ok());
        let prefill = told_of(report(&mut peer).await);
        assert_eq!(prefill.side, i32::from(proto::Side::Prefill), "{road}");
        if road != "its own call" {
            let stood = Arc::ptr_eq(&sent, &first);
            assert_eq!(stood, road == "the first decode", "{road}");
            let at = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &sent));
            let row = pair.rows(at.expect("a listed decode")).1;
            let told = told_of(report(&mut peer).await);
            let stated = (told.served, told.side, told.lease_id);
            let decode = i32::from(proto::Side::Decode);
            assert_eq!(stated, (row.0, decode, prefill.lease_id), "{road}");
        }
        assert!(silent(&mut peer), "{road}");
        assert!(!placement.owes_events(), "{road}");
    }

    // The road of a host that keeps the sides: the two halves of the
    // pair's decode side reach the same read of the row.
    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let first = placement
        .decode
        .clone()
        .expect("the first decision's decode");
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    prefill.sent();
    trip(&first);
    let ask = decode.decode_asked(&host.objects, &request, WAIT);
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    let taken = decode.decode_placed(unasked, &request);
    let taken = taken.expect("the engine's own decode");
    assert!(!Arc::ptr_eq(&taken, &first), "another decode is taken");
    decode.sent();
    let ends = (prefill.side_end(), decode.side_end());
    ends.0.reported(ok());
    ends.1.reported(ok());
    drop((prefill, ends.0));
    let told_first = told_of(report(&mut peer).await);
    drop((decode, ends.1));
    let told = told_of(report(&mut peer).await);
    let at = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &taken));
    let row = pair.rows(at.expect("a listed decode")).1;
    let sides = (
        i32::from(proto::Side::Prefill),
        i32::from(proto::Side::Decode),
    );
    assert_eq!((told_first.side, told.side), sides, "its sides");
    let stated = (told.served, told.lease_id);
    assert_eq!(stated, (row.0, told_first.lease_id), "its sides");
    assert!(silent(&mut peer), "its sides");
}

/// A decode the host's own engine takes by the two halves under another
/// routing key than the pair's first decision read is counted under that
/// key, as behind the engine's own call: the answer a host keeps hands its
/// guard back under it, where the decode stands and where it moves. Here
/// the first decision is made under a document that states no sessions
/// rule, and one that states a rule by a header comes in force behind the
/// prefill's send.
#[tokio::test(start_paused = true)]
async fn an_answers_guard_follows_the_key_its_hosts_engine_read_by_the_two_halves() {
    const KEY: &str = "talk-9";
    let talks = [("x-talk", KEY)];
    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let host = &pair.host;
    let request = PlaceRequest {
        headers: &talks,
        ..again(&pair)
    };
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    let _prefill = answers.prefill.guard(None);
    let ahead = answers.decode.ahead(None);
    let keyed = || -> usize {
        let count = |at| pair.workers(at).1.routing_key_inflight(KEY);
        (0..2).map(count).sum()
    };
    assert_eq!(keyed(), 0, "the first decision read no key");

    let mut ruled = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    ruled.generation = 2;
    ruled.plans.pd_pair.decode = DecodePick::AfterPrefill;
    ruled.view.headers = vec!["x-talk".to_owned()];
    for binding in &mut ruled.bindings {
        let rule = serde_json::from_str(r#"{"sticky_header":"x-talk"}"#);
        binding.sessions = Some(rule.expect("a sessions rule"));
    }
    let ruled = AppliedSpec::validate(&ruled).expect("the document validates");
    let applied = host.engine.apply(ruled);
    applied.expect("a number above the standing one");

    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &request, WAIT));
    let ask = ask.expect("a call is owed");
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    let (moved, guard) = answers.decode.decode_placed(ahead, |side, _, _| {
        side.decode_placed(unasked, &request).ok()
    });
    let taken = moved.as_ref().unwrap_or(&answers.decode).worker();
    assert!(guard.counts(taken), "the guard is on the decode taken");
    let counted = (taken.routing_key_inflight(KEY), keyed());
    assert_eq!(counted, (1, 1), "under the key the engine read");
}

/// A decode the host's own engine takes by the two halves reads its first
/// decode without the request under the key its host's guard counts under,
/// as behind the engine's own call. Here the first decision is made under a
/// document that states no sessions rule, and the host's guard counts the
/// request under its route's own key. A document that states a rule by that
/// key's header under a cap of two comes in force behind the prefill's
/// send, and the session's first request runs on the same decode. The pin
/// holds one other request: the decode stands, and the guard keeps its key.
/// Read with the request itself, the pin would stand at its cap and the
/// decode would move.
#[tokio::test(start_paused = true)]
async fn a_decode_taken_by_the_two_halves_is_read_without_the_request_under_its_guards_key() {
    const KEY: &str = "talk-9";
    let talks = [("x-talk", KEY)];
    let mut peer = Peer::speaking(4, 2);
    peer.read_hello().await;
    // The decode is picked by the fewest requests: a load on the other
    // decode names the first.
    let mut document = PolicySpec::pair_presets("round_robin", "least_load").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let pair = PairHost::of(engine_of(&document), 2, 0, &peer).paired_with_all();
    let host = &pair.host;
    let (held, other) = (pair.workers(0).1, pair.workers(1).1);
    let request = PlaceRequest {
        headers: &talks,
        ..again(&pair)
    };
    let busy = Answer::Busy(proto::Busy::default());
    (0..2).for_each(|_| other.increment_load());
    let (_, asked) = host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    assert!(
        Arc::ptr_eq(answers.decode.worker(), held),
        "the first decode"
    );
    let _prefill = answers.prefill.guard(None);
    let ahead = answers.decode.ahead(Some(KEY));
    assert_eq!(held.routing_key_inflight(KEY), 1, "under the route's key");

    document.generation = 2;
    document.view.headers = vec!["x-talk".to_owned()];
    for binding in &mut document.bindings {
        let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","inflight_cap":2}"#);
        binding.sessions = Some(rule.expect("a sessions rule"));
    }
    let ruled = AppliedSpec::validate(&document).expect("the document validates");
    let applied = host.engine.apply(ruled);
    applied.expect("a number above the standing one");
    // The session's first request under the rule runs on the same decode.
    let first = PlaceRequest {
        headers: &talks,
        ..PairHost::request("\u{2}", pair.lists(&Open))
    };
    let session = host.engine.place(&first).expect("the session's first");
    (0..2).for_each(|_| other.decrement_load());
    let session = PlacedPair::by_engine(session, Stated::nothing()).expect("two answers");
    assert!(
        Arc::ptr_eq(session.decode.worker(), held),
        "the pin's decode"
    );
    let _guards = (session.prefill.guard(None), session.decode.guard(None));
    assert_eq!(held.routing_key_inflight(KEY), 2, "the session's two");

    let mut called = PlaceRequest {
        headers: &talks,
        ..again(&pair)
    };
    called.counted_on_decode = true;
    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &called, WAIT));
    let ask = ask.expect("a call is owed");
    let unasked = timeout(PATIENCE, ask).await.expect("nothing is asked");
    let (moved, guard) = answers.decode.decode_placed(ahead, |side, _, _| {
        side.decode_placed(unasked, &called).ok()
    });
    assert!(moved.is_none() && guard.counts(held), "the pin had room");
    let counted = [held, other].map(|decode| decode.routing_key_inflight(KEY));
    assert_eq!(counted, [2, 0], "the key's count stands");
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

    // The queue names a ticket, and a host that holds no request is
    // answered as queued all the same. It gives the ticket up by name.
    let numbered = proto::Queue {
        ticket: 7,
        ..proto::Queue::default()
    };
    let told = Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(numbered)),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert_eq!(asked.place(&host.request()).err(), Some(Unplaced::Queued));
    let gone = held::given_up(7, Reason::Abandoned);
    assert_eq!(report(&mut peer).await, gone);
    assert!(silent(&mut peer), "neither answer holds a lease");
}

/// A controller's refusal under a limit is the request's answer, and its
/// host reads it as its own engine's. The shed keeps the limits' name
/// through the door, so the engine's typed read says a limit's refusal
/// with its hint ([`Unplaced::refusal`]). A hint of zero crosses as zero,
/// and reads as no retry.
#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_under_a_limit_is_read_as_a_limits() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    for (hint, read) in [(7, NonZeroU16::new(7)), (0, None)] {
        let shed = proto::Shed {
            reason: proto::ShedReason::FlowLimit.into(),
            emptied_by: ADMISSION_LIMIT.to_owned(),
            retry_after_secs: u32::from(hint),
            ..proto::Shed::default()
        };
        let told = Answer::Decision(proto::Decision {
            outcome: Some(Told::Shed(shed)),
            ..proto::Decision::default()
        });
        let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
        assert!(asked.refused(), "a shed");
        let answer = asked.place(&host.request()).err();
        let answer = answer.expect("the request is refused");
        let shed = Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION_LIMIT,
            retry_after_secs: hint,
            side: None,
        };
        assert_eq!(answer, shed, "a hint of {hint}");
        let limit = Refusal::Limit { retry_after: read };
        assert_eq!(answer.refusal(), Some(limit), "a hint of {hint}");
    }
    assert!(silent(&mut peer), "a refusal holds no lease");
}

/// The word of an answer given up is said of an answer that picked, and
/// of no other. A controller's shed and its queue, a controller that gave
/// no answer, a request the call does not ask and one asked while no
/// session stood each say none beside their answer.
#[tokio::test(start_paused = true)]
async fn the_word_of_an_answer_given_up_is_said_of_a_pick_alone() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let unpicked = |outcome| {
        Answer::Decision(proto::Decision {
            outcome: Some(outcome),
            ..proto::Decision::default()
        })
    };
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        ..proto::Shed::default()
    };
    let refusals = [
        unpicked(Told::Shed(shed)),
        unpicked(Told::Queue(proto::Queue::default())),
    ];
    for told in refusals {
        let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
        let (placed, gave_up) = asked.place_saying(&host.request());
        assert!(placed.is_err(), "the refusal is the request's answer");
        assert_eq!(gave_up, None, "a refusal");
    }

    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    assert!(asked.unavailable().is_some(), "its cause is read ahead");
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert!(host.decided_itself(&placed.expect("a placement")));
    assert_eq!(gave_up, None, "no answer was held");

    let no_wait =
        host.engine
            .place_asked(&host.link, &host.objects, &host.request(), Duration::ZERO);
    let (placed, gave_up) = no_wait.await.place_saying(&host.request());
    assert!(host.decided_itself(&placed.expect("a placement")));
    assert_eq!(gave_up, None, "no time to wait for an answer");

    // The call's own rule asks no controller of a request over no list.
    let no_list = PlaceRequest::of(MODEL, WorkerLists::None);
    let asked = host.ask(&no_list).await;
    assert!(asked.unavailable().is_none(), "not asked: no cause");
    let (_, gave_up) = asked.place_saying(&no_list);
    assert_eq!(gave_up, None, "a request the call does not ask");

    peer.end_session().await;
    let asked = host.ask(&host.request()).await;
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert!(host.decided_itself(&placed.expect("a placement")));
    assert_eq!(gave_up, None, "no session stood at the ask");
}

/// One request placed by its answer `asked`: by the one placing call
/// ([`InProcess::place_by`]) where `by_one_call`, and by the second half
/// with its word otherwise.
fn placed_by<'a>(
    host: &Host,
    by_one_call: bool,
    request: &PlaceRequest<'a>,
    asked: Asked<'_, Members>,
) -> (Result<Placement<'a>, Unplaced>, Option<GivenUp>) {
    if by_one_call {
        host.engine.place_by(request, Some(asked))
    } else {
        asked.place_saying(request)
    }
}

/// The one placing call with an answer is the second half with its word.
/// Each of an answer's four states is read through both calls, and both
/// answer alike: a request the call does not ask, a controller that gave
/// no answer, a controller's refusal, and a pick, which is given up with
/// its word where no target of it holds and placed on the worker it names
/// where one does.
#[tokio::test(start_paused = true)]
async fn the_one_placing_call_places_by_an_answer_as_the_second_half_does() {
    for by_one_call in [false, true] {
        let mut peer = Peer::new(4);
        peer.read_hello().await;
        let host = Host::new(2, &peer);

        // The call's own rule asks no controller of a request over no list.
        let no_list = PlaceRequest::of(MODEL, WorkerLists::None);
        let own = host.engine.place(&no_list).err();
        assert!(own.is_some(), "the engine's own refusal");
        let asked = host.ask(&no_list).await;
        let (placed, gave_up) = placed_by(&host, by_one_call, &no_list, asked);
        assert_eq!((placed.err(), gave_up), (own, None), "not asked");

        let busy = Answer::Busy(proto::Busy::default());
        let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
        let (placed, gave_up) = placed_by(&host, by_one_call, &host.request(), asked);
        assert!(host.decided_itself(&placed.expect("a placement")));
        assert_eq!(gave_up, None, "no answer was held");

        let queue = Answer::Decision(proto::Decision {
            outcome: Some(Told::Queue(proto::Queue::default())),
            ..proto::Decision::default()
        });
        let (_, asked) = host.asked(&mut peer, &host.request(), queue).await;
        let (placed, gave_up) = placed_by(&host, by_one_call, &host.request(), asked);
        assert_eq!((placed.err(), gave_up), (Some(Unplaced::Queued), None));

        let unheld = pick_of(&[WorkerId(999)]);
        let (_, asked) = host.asked(&mut peer, &host.request(), unheld).await;
        let (placed, gave_up) = placed_by(&host, by_one_call, &host.request(), asked);
        assert!(host.decided_itself(&placed.expect("the host's own")));
        assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
        assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

        let held = pick_of(&[host.rows[1]]);
        let (_, asked) = host.asked(&mut peer, &host.request(), held).await;
        let (placed, gave_up) = placed_by(&host, by_one_call, &host.request(), asked);
        let placement = placed.expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        assert_eq!((placement.profile, gave_up), ("controller", None));
        assert!(silent(&mut peer), "its lease stands");
    }
}

/// Where the controller gives no answer, the host's engine decides the
/// request: the controller says it is busy, no answer comes within the
/// wait, the wait is zero, the request states items over one list or is
/// over no list, or no session stands. A request the call does not ask is
/// sent nothing of.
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

    let no_list = PlaceRequest::of(MODEL, WorkerLists::None);
    let asked = host.ask(&no_list).await;
    assert!(unsent(&mut peer), "a request over no list is not asked");
    let own = host.engine.place(&no_list).map(|placed| placed.profile);
    assert_eq!(asked.place(&no_list).map(|placed| placed.profile), own);

    assert!(silent(&mut peer), "no answer was held");
    peer.end_session().await;
    let asked = host.ask(&host.request()).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));
}

/// A host's engine that decides by turns under an admission of one limit:
/// two requests a minute in `enforce`, at a share of a half. The host's own
/// budget is one request a minute.
fn limited() -> InProcess {
    let written = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "round_robin": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "batch": {
            "enabled": true,
            "share": 0.5,
            "limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "round_robin", "admission": "batch" }]
    }"#;
    let document: PolicySpec = serde_json::from_str(written).expect("a well-formed document");
    engine_of(&document)
}

/// A controller that gives no answer leaves the request to its host, and
/// the host's engine charges it in its own limits, by `share`. Of two
/// requests a minute at a share of a half the host places one alone, and
/// refuses the next as its own limit's: under the limits' name, with the
/// seconds until its budget has room.
#[tokio::test(start_paused = true)]
async fn a_host_its_controller_leaves_alone_counts_its_own_share_of_a_limit() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::of(limited(), 2, &peer);
    let busy = || Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    let placement = asked.place(&host.request());
    let placement = placement.expect("the host's one request a minute");
    assert_eq!(placement.profile, "round_robin", "the host's own engine");
    drop(placement);
    let (_, asked) = host.asked(&mut peer, &host.request(), busy()).await;
    let refused = asked.place(&host.request()).err();
    let refusal = refused.and_then(|refused| refused.refusal());
    let hinted = matches!(
        refusal,
        Some(Refusal::Limit {
            retry_after: Some(_)
        })
    );
    assert!(hinted, "{refusal:?}");
}

/// A host reads why its controller gave no answer, ahead of the second
/// half and as its link said it: a controller that left the request to
/// its host, under its reason and with the wait it names, an answer nobody
/// can read, an answer that did not come within the wait, an ask under an
/// id still in flight, a stream with no credit left, and a session that
/// ended under the ask. The host's engine decides each.
#[tokio::test(start_paused = true)]
async fn a_host_reads_why_its_controller_gave_no_answer() {
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = Answer::Busy(proto::Busy {
        reason: BusyReason::QueueDepth.into(),
        retry_after_micros: 700,
    });
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let cause = asked.unavailable();
    let told = |busy: &proto::Busy| (busy.reason(), busy.retry_after_micros);
    assert!(
        matches!(cause, Some(Unavailable::Busy(busy)) if told(busy) == (BusyReason::QueueDepth, 700)),
        "{cause:?}"
    );
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));

    let unread = Answer::Decision(proto::Decision::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), unread).await;
    let cause = asked.unavailable();
    assert!(
        matches!(cause, Some(Unavailable::Unsent(Error::NoDecision(_)))),
        "{cause:?}"
    );

    // No answer within the wait: the link's own bound ends the ask, and
    // its id stays taken until its answer comes.
    let late = timeout(PATIENCE, host.ask(&host.request()));
    let asked = late.await.expect("the wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let asked = host.ask(&host.request()).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::InFlight)));
    // Three asks left on a stream of three: the next has no credit.
    let other = PlaceRequest {
        request_id: Some("\u{2}"),
        ..host.request()
    };
    let asked = host.ask(&other).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
    let placement = asked.place(&other).expect("a placement");
    assert!(host.decided_itself(&placement));

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let mut ask = pin!(host.ask(&host.request()));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    peer.end_session().await;
    let asked = timeout(PATIENCE, ask).await.expect("the end ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));
}

/// What keeps an ask from leaving is read as its cause, the same way: a
/// hard demand the session's protocol does not state, a wait of no time,
/// and no session on the link. An answer that is held states no cause,
/// whatever it says and whether or not a target of it holds. Neither does
/// a request the call asks no controller of by its own rule, whatever the
/// link's state: a request over no list, and an encode request with items
/// that names its worker.
#[tokio::test(start_paused = true)]
async fn what_keeps_an_ask_from_leaving_is_read_as_its_cause() {
    let mut old = Peer::speaking(1, 1);
    old.read_hello().await;
    let host = Host::new(3, &old);
    let demanding = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..host.request()
    };
    let asked = host.ask(&demanding).await;
    let cause = asked.unavailable();
    let unstated = Error::OutOfRange("constraints.demands");
    assert!(
        matches!(cause, Some(Unavailable::Unsent(error)) if error.to_string() == unstated.to_string()),
        "{cause:?}"
    );
    assert!(poll(pin!(old.requests.next())).is_pending(), "nothing sent");

    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let pair = PairHost::of(preset("consistent_hashing"), 2, 2, &peer);
    let host = &pair.host;
    let (link, objects) = (&host.link, &host.objects);
    let no_wait = host
        .engine
        .place_asked(link, objects, &host.request(), Duration::ZERO);
    assert!(matches!(
        no_wait.await.unavailable(),
        Some(Unavailable::Late)
    ));

    let queued = Answer::Decision(proto::Decision {
        outcome: Some(Told::Queue(proto::Queue::default())),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &host.request(), queued).await;
    assert!(asked.unavailable().is_none(), "its queue is an answer");
    let told = pick_of(&[WorkerId(999)]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert!(asked.unavailable().is_none(), "a pick is an answer");
    let own = host
        .engine
        .place(&host.request())
        .map(|placed| placed.profile);
    let placed = asked.place(&host.request()).map(|placed| placed.profile);
    assert_eq!(placed, own, "none of its targets holds");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    // The call's own rule states no cause, with a session and with none.
    let no_list = PlaceRequest::of(MODEL, WorkerLists::None);
    assert!(host.ask(&no_list).await.unavailable().is_none());
    let three = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let keys = [Identity::NONE];
    let headers = [(target::TARGET, "1")];
    let naming = PlaceRequest {
        request_id: Some(ID),
        headers: &headers,
        encode: Some(EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        }),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    assert!(host.ask(&naming).await.unavailable().is_none());
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "neither left"
    );

    peer.end_session().await;
    let asked = host.ask(&host.request()).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    assert!(host.ask(&no_list).await.unavailable().is_none());
    assert!(host.ask(&naming).await.unavailable().is_none());
    // The same items under no number are a request the call asks.
    let no_header: [(&str, &str); 0] = [];
    let unnamed = PlaceRequest {
        headers: &no_header,
        ..naming
    };
    let asked = host.ask(&unnamed).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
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

/// `told`, a pick, with each of its leases stating `span_ms` as its
/// dispatch span.
fn spanning(told: Answer, span_ms: u32) -> Answer {
    let Answer::Decision(mut told) = told else {
        panic!("a pick is a decision");
    };
    for lease in &mut told.leases {
        lease.dispatch_ttl_ms = span_ms;
    }
    Answer::Decision(told)
}

/// What a host's own placement of a single request tells its controller:
/// no dispatch, and its end once, as a completion that names the worker's
/// row under an id of the host's own, which no lease of the controller's
/// is.
async fn tells_its_one_end(host: &Host, peer: &mut Peer, placement: &mut Placement<'_>) {
    let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    let at = host.workers.iter().position(listed);
    placement.sent(Side::Single);
    assert!(silent(peer), "no dispatch is said");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    let told = told_of(report(peer).await);
    assert_eq!(told.served, host.rows[at.expect("a listed worker")].0);
    assert_eq!(told.lease_id >> 63, 1, "an id of the host's own");
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(silent(peer), "its end is told once");
}

/// An answer held past its lease's dispatch deadline is not placed. Its
/// lease is given up first, as abandoned, and the host's engine decides
/// the request: a single's lease, both sides of a pair's in one word, and
/// the prefill's by name where the pair asks its decode later. A late
/// pick none of whose targets holds is given up as abandoned too: the
/// deadline's test stands ahead of the walk. The host's own placement
/// tells the controller each end once, under an id of the host's own, and
/// nothing under the lease it gave up. The deadline is the span the answer
/// states, counted from the instant the ask left: a span of zero is past
/// at once, so the case waits for nothing. Inside its deadline the same
/// answer is placed on the worker it names. The call that says a word
/// says the deadline's for each answer given up, and none for the one
/// placed.
#[tokio::test(start_paused = true)]
async fn an_answer_held_past_its_dispatch_deadline_is_given_up_and_the_host_decides() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let late = spanning(pick_of(&[host.rows[1]]), 0);
    let (_, asked) = host.asked(&mut peer, &host.request(), late).await;
    assert!(asked.unavailable().is_none(), "a late answer is an answer");
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let mut placement = placed.expect("the host's own");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    tells_its_one_end(&host, &mut peer, &mut placement).await;

    // None of a late pick's targets holds: its word is the deadline's, and
    // no failed commit's.
    let late = spanning(pick_of(&[WorkerId(999)]), 0);
    let (_, asked) = host.asked(&mut peer, &host.request(), late).await;
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let mut placement = placed.expect("the host's own");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    tells_its_one_end(&host, &mut peer, &mut placement).await;

    // A pair: both sides in one word, and the host's own pair tells its
    // two ends under one id.
    let pair = PairHost::of(paired(), 2, 0, &peer);
    let stated = PairHost::request("\u{2}", pair.lists(&Open));
    let late = spanning(pairs_of(&[pair.rows(1)]), 0);
    let (_, asked) = pair.host.asked(&mut peer, &stated, late).await;
    let (placed, gave_up) = asked.place_saying(&stated);
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let mut placement = placed.expect("the host's own pair");
    assert_ne!(placement.profile, "controller");
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));
    let decode = placement.decode.clone().expect("a pair's decode");
    let prefill = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).0, &placement.worker));
    let decode = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).1, &decode));
    let rows = (
        pair.rows(prefill.expect("a listed prefill")).0,
        pair.rows(decode.expect("a listed decode")).1,
    );
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    let first = told_of(report(&mut peer).await);
    let second = told_of(report(&mut peer).await);
    assert_eq!((first.served, second.served), (rows.0 .0, rows.1 .0));
    assert_eq!(first.lease_id, second.lease_id, "one id a placement");
    assert_eq!(first.lease_id >> 63, 1, "an id of the host's own");
    assert!(silent(&mut peer));

    let in_time = pick_of(&[host.rows[1]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), in_time).await;
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert_eq!(gave_up, None, "an answer placed says no word");
    let placement = placed.expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert_eq!(placement.profile, "controller");
    assert!(silent(&mut peer), "its lease stands");

    // A pair that asks its decode later holds the prefill's lease alone:
    // the controller hears that side's release by name.
    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer);
    let request = again(&pair);
    let late = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let late = spanning(late, 0);
    let (sent, asked) = pair
        .host
        .asked_beside(&mut peer, &request, late, None)
        .await;
    assert!(sent.decode_later, "the frame states the later decode");
    let mut placement = asked.place(&request).expect("the host's own pair");
    assert_ne!(placement.profile, "controller");
    let by_name = Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: Reason::Abandoned.into(),
        side: proto::Side::Prefill.into(),
    });
    assert_eq!(report(&mut peer).await, by_name);
    let prefill = (0..2).find(|&at| Arc::ptr_eq(pair.workers(at).0, &placement.worker));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let told = told_of(report(&mut peer).await);
    assert_eq!(
        told.served,
        pair.rows(prefill.expect("a listed prefill")).0 .0
    );
    assert_eq!(told.lease_id >> 63, 1, "an id of the host's own");
    assert!(silent(&mut peer));
}

/// A host that waits between the two halves reads its controller's
/// refusal first. The reader says yes for a shed and for a queue, and the
/// placing behind it answers that refusal, as it does with no read ahead.
/// It says no for an answer that picks, and where the controller gave no
/// answer.
#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_is_read_ahead_of_the_placing() {
    let mut peer = Peer::new(4);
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
    assert!(asked.refused(), "a shed");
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
    assert!(asked.refused(), "a queue");
    assert_eq!(asked.place(&host.request()).err(), Some(Unplaced::Queued));
    assert!(silent(&mut peer), "neither answer holds a lease");

    let told = pick_of(&[host.rows[0]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    assert!(!asked.refused(), "a pick");
    drop(asked);
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));

    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    assert!(!asked.refused(), "no answer");
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));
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

/// A ring that says a text stands at its length, and a head a thousand or
/// two past its own: a gateway's two recipes, told apart. Nothing walks it
/// here: a controller's answer places the request.
#[derive(Debug)]
struct ByLength;

impl LentRing for ByLength {
    fn position(&self, key: &str) -> u64 {
        key.len() as u64
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        Some(match head {
            Head::Tokens(ids) => 1_000 + ids.len() as u64,
            Head::Text(text) => 2_000 + text.len() as u64,
        })
    }

    fn walk(&self, position: u64, _: &mut dyn FnMut(&str) -> bool) {
        panic!("the ring was walked from {position}");
    }
}

/// The frame of a request that lends its host's ring states the places
/// the host's own request states on that ring, under a document whose
/// word for the request is one list of places. Under a ring that places
/// the routing value by its own text that is one place, the lender's
/// answer for the text. Under the prefix form it is the lender's answer
/// for each head, the deepest head's first: the routing value's as a
/// head, else the prompt's heads'. The wire contract spells both recipes,
/// and a controller walks its lay of the ring from the places. A request
/// that lends no ring states none, and neither does one with no routing
/// value under the plain ring, nor one under a document with no ring.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_places_its_documents_word_reads_on_a_lent_ring() {
    // A window of seven: no ask of the case is answered.
    let mut peer = Peer::new(7);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let mut asks = 0_u8;
    // The places the host's own request states, then its frame's.
    let mut places = |name: &str, headers: &dyn HeaderRead, lent: bool| {
        let host = Host::of(preset(name), 3, &peer);
        // Each ask under an id of its own: an earlier one's stays taken.
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            request_id: Some(&id),
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            headers,
            ring: lent.then_some(ring),
            ..host.request()
        };
        let made = Made::new(host.engine, &request, &[]);
        let own = made.make(host.engine.standing_spec()).facts;
        let own = own.ring_positions.to_vec();
        let sent = host.frame(&mut peer, &request);
        let sent = sent.facts.expect("the request's facts").ring_positions;
        (own, sent)
    };
    let text = "conv-1".len() as u64;
    let ring = "consistent_hashing";
    assert_eq!(places(ring, &keyed, true), (vec![text], vec![text]));
    assert_eq!(places(ring, &keyed, false), (Vec::new(), Vec::new()));
    assert_eq!(places(ring, &(), true), (Vec::new(), Vec::new()));
    // The prefix form: the key's place as a head, and a prompt's heads.
    let head = vec![2_000 + text];
    assert_eq!(places("prefix_hash", &keyed, true), (head.clone(), head));
    let (heads, sent) = places("prefix_hash", &(), true);
    assert!(!heads.is_empty(), "the host's own request reads its heads");
    assert_eq!(sent, heads, "the heads' places cross as they are stated");
    assert_eq!(places("prefix_hash", &(), false), (Vec::new(), Vec::new()));
    assert_eq!(
        places("round_robin", &keyed, true),
        (Vec::new(), Vec::new())
    );
}

/// The frame states the size of the request's body as the request states
/// it (`DecideRequest.body_tokens`), and none for a request that states
/// none. The count its facts state is the prompt's own beside either. So
/// it is over a session of the oldest protocol too: no session holds the
/// word back.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_size_a_request_states_of_its_body() {
    let tokens = (0..600).collect::<Vec<u32>>();
    let prompt = Prompt {
        tokens: Some(&tokens),
        ..Prompt::NONE
    };
    for protocol in [3, 1] {
        let mut peer = Peer::speaking(2, protocol);
        peer.read_hello().await;
        let host = Host::new(3, &peer);
        let sized = PlaceRequest {
            prompt,
            body_tokens: 4_096,
            ..host.request()
        };
        let sent = host.frame(&mut peer, &sized);
        let count = sent.facts.map(|facts| facts.prompt_tokens);
        assert_eq!((sent.body_tokens, count), (4_096, Some(600)), "{protocol}");
        // Under an id of its own: the first ask's stays taken while it waits.
        let bare = PlaceRequest {
            request_id: Some("\u{2}"),
            prompt,
            ..host.request()
        };
        let sent = host.frame(&mut peer, &bare);
        let count = sent.facts.map(|facts| facts.prompt_tokens);
        assert_eq!((sent.body_tokens, count), (0, Some(600)), "{protocol}");
    }
}

/// The frame states the tenant its request states, and none for a request
/// that states none: its controller passes such a frame through a limit
/// by tenant uncounted.
#[tokio::test(start_paused = true)]
async fn the_frame_states_no_tenant_for_a_request_that_states_none() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let sent = host.frame(&mut peer, &host.request());
    let tenant = sent.facts.map(|facts| facts.tenant);
    assert_eq!(tenant, Some(None), "no tenant stated");
    // Under an id of its own: the first ask's stays taken while it waits.
    let named = PlaceRequest {
        request_id: Some("\u{2}"),
        tenant: Some("acme"),
        ..host.request()
    };
    let sent = host.frame(&mut peer, &named);
    let tenant = sent.facts.and_then(|facts| facts.tenant);
    assert!(tenant.is_some(), "the tenant the request states");
}

/// A pair's frame states the one list of places its two sides read. Under
/// a pair of two rings of the prefix form that is the lender's answer for
/// the routing value as a head, else for each head of the prompt, as the
/// host's own request states them. A pair whose sides read the ring by two
/// words is stated a list a side by its host, and its frame states none: a
/// controller places such a pair by its stages' own rings.
#[tokio::test(start_paused = true)]
async fn a_pairs_frame_states_the_one_list_its_two_sides_read() {
    // A window of three: no ask of the case is answered.
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let gate = Gate {
        full: usize::MAX,
        no_room: usize::MAX,
        asked: RefCell::default(),
    };
    let mut asks = 0_u8;
    // The prefill side's places as the host's own request states them,
    // whether the decode side is stated a list of its own, and the
    // frame's places.
    let mut places = |sides: [&str; 2], headers: &dyn HeaderRead| {
        let mut document = PolicySpec::pair_presets(sides[0], sides[1]).expect("presets");
        document.generation = 1;
        let pair = PairHost::of(engine_of(&document), 2, 0, &peer);
        // Each ask under an id of its own: an earlier one's stays taken.
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&tokens),
                ..Prompt::NONE
            },
            headers,
            ring: Some(ring),
            ..PairHost::request(&id, pair.lists(&gate))
        };
        let made = Made::new(pair.host.engine, &request, &[]);
        let own = made.make(pair.host.engine.standing_spec()).facts;
        let own = (
            own.ring_positions.to_vec(),
            own.decode_ring_positions.is_some(),
        );
        let sent = pair.host.frame(&mut peer, &request);
        let sent = sent.facts.expect("the request's facts").ring_positions;
        (own, sent)
    };
    let text = "conv-1".len() as u64;
    let prefix = ["prefix_hash"; 2];
    let head = vec![2_000 + text];
    assert_eq!(places(prefix, &keyed), ((head.clone(), false), head));
    let ((heads, apart), sent) = places(prefix, &());
    assert!(!heads.is_empty() && !apart, "one list is both sides'");
    assert_eq!(sent, heads, "the heads' places cross as they are stated");
    // Two words: the prefill side by the value's text, the decode side
    // by the value as a head.
    let ((prefill, apart), sent) = places(["consistent_hashing", "prefix_hash"], &keyed);
    assert_eq!((prefill, apart), (vec![text], true), "a list a side");
    assert!(sent.is_empty(), "two lists cross in no frame");
}

/// A frame states its places by the rule of its request's own binding,
/// under a document whose two bindings read a hash ring by two rules for
/// one model. `ring` places a routing value by its own text, and `near`
/// places by a head of sixteen tokens. Prompts of 32 token ids or more are
/// the first binding's and every other request is the second's, with
/// `ring` on the long prompts and then on the short ones. The frame of
/// `ring`'s request states the one place its lender answers for the
/// value's text, and none where it bears no value. The frame of `near`'s
/// request states its heads' places as its host's own request states
/// them: the value's as a head, else its prompt's. The host's own request
/// is made by the request's own binding, and its frame is asked the same
/// word. Made by the model's first profile that reads a ring, `near`'s
/// request would state a value's place under `ring` first, and `ring`'s
/// a head's under `near` first.
#[tokio::test(start_paused = true)]
async fn the_frame_states_a_place_by_the_rule_of_its_requests_own_binding() {
    // A window of eight: no ask of the case is answered.
    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let keyed = [("x-smg-routing-key", "conv-1")];
    let tokens: Vec<u32> = (0..64).collect();
    let text = "conv-1".len() as u64;
    let mut asks = 0_u8;
    for (long, short) in [("ring", "near"), ("near", "ring")] {
        let by_header = r#""routing_key":{"sources":[{"header":"x-smg-routing-key"}]}"#;
        let document = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{
                  "near":{{"score":[{{"consistent-hash":{{"prefix_tokens":16}}}}],
                          "pick":"best"}},
                  "ring":{{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}}}},
                "bindings":[
                  {{"match":{{"model":"*","prompt_tokens":{{"min":32}}}},"profile":"{long}",
                    {by_header}}},
                  {{"match":{{"model":"*"}},"profile":"{short}",{by_header}}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&document).expect("a well-formed document");
        // A gateway's catalog: it lends its ring and asks by the placing
        // calls.
        let catalog = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let host = Host::of(
            InProcess::new(spec.expect("the document validates")),
            3,
            &peer,
        );
        // The places the host's own request of `ids` states, then its
        // frame's. Each ask goes under an id of its own: an earlier one's
        // stays taken.
        let mut places = |ids: &[u32], headers: &dyn HeaderRead| {
            asks += 1;
            let id = char::from(asks).to_string();
            let ring: &dyn LentRing = &ByLength;
            let request = PlaceRequest {
                request_id: Some(&id),
                prompt: Prompt {
                    tokens: Some(ids),
                    ..Prompt::NONE
                },
                headers,
                ring: Some(ring),
                ..host.request()
            };
            let made = Made::new(host.engine, &request, &[]);
            let own = made.make(host.engine.standing_spec()).facts;
            let own = own.ring_positions.to_vec();
            let sent = host.frame(&mut peer, &request);
            let sent = sent.facts.expect("the request's facts").ring_positions;
            (own, sent)
        };
        // `ring`'s prompt and `near`'s: the long one is the first binding's.
        let (by_key, by_head) = if long == "ring" {
            (&tokens[..], &tokens[..24])
        } else {
            (&tokens[..24], &tokens[..])
        };
        assert_eq!(places(by_key, &keyed), (vec![text], vec![text]), "{long}");
        assert_eq!(places(by_key, &()), (Vec::new(), Vec::new()), "{long}");
        let head = vec![2_000 + text];
        let stated = (head.clone(), head);
        assert_eq!(places(by_head, &keyed), stated, "{long}: the value's head");
        let (heads, sent) = places(by_head, &());
        assert!(!heads.is_empty(), "{long}: its own request reads its heads");
        assert_eq!(sent, heads, "{long}: the heads' places cross as stated");
    }
}

/// Each frame states the heads its request's own binding cuts, under a
/// document whose two bindings place by a prompt's heads at two depths for
/// one model: `near` by a head of sixteen tokens and `far` by one of
/// thirty-two. Prompts of 48 token ids or more are the first binding's and
/// every other request is the second's, with `far` on the long prompts and
/// then on the short ones. Both prompts hold more than either depth and
/// begin alike, so each rule cuts them one list: the list a document of
/// that one profile states. A frame states the list of its own binding's
/// rule, as its host's own request does. Made by the model's first profile
/// that reads a ring, both frames would state the first binding's list,
/// and a controller that decides each by its own binding would walk its
/// ring from another rule's place.
#[tokio::test(start_paused = true)]
async fn each_frame_states_the_heads_its_own_bindings_rule_cuts() {
    // A window of four: no ask of the case is answered.
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let tokens: Vec<u32> = (0..64).collect();
    let near = r#""near":{"score":[{"consistent-hash":{"prefix_tokens":16}}],"pick":"best"}"#;
    let far = r#""far":{"score":[{"consistent-hash":{"prefix_tokens":32}}],"pick":"best"}"#;
    // An engine over `profiles` and `bindings`, under a gateway's catalog:
    // it lends its ring and asks by the placing calls.
    let engine_under = |profiles: &str, bindings: &str| {
        let document = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{{profiles}}},"bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&document).expect("a well-formed document");
        let catalog = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        InProcess::new(spec.expect("the document validates"))
    };
    let mut asks = 0_u8;
    // The places the host's own request of `ids` states, then its frame's
    // where one is asked. Each ask goes under an id of its own: an earlier
    // one's stays taken.
    let mut places = |host: &Host, ids: &[u32], framed: Option<&mut Peer>| {
        asks += 1;
        let id = char::from(asks).to_string();
        let ring: &dyn LentRing = &ByLength;
        let request = PlaceRequest {
            request_id: Some(&id),
            prompt: Prompt {
                tokens: Some(ids),
                ..Prompt::NONE
            },
            ring: Some(ring),
            ..host.request()
        };
        let made = Made::new(host.engine, &request, &[]);
        let own = made.make(host.engine.standing_spec()).facts;
        let own = own.ring_positions.to_vec();
        let sent = framed.map(|peer| {
            let sent = host.frame(peer, &request);
            sent.facts.expect("the request's facts").ring_positions
        });
        (own, sent)
    };
    // What each rule alone cuts of the long prompt, and of the short one.
    let (long, short) = (&tokens[..], &tokens[..40]);
    let all = |name: &str| format!(r#"{{"match":{{"model":"*"}},"profile":"{name}"}}"#);
    let alone = Host::of(engine_under(near, &all("near")), 3, &peer);
    let (by_near, _) = places(&alone, long, None);
    assert_eq!(
        places(&alone, short, None).0,
        by_near,
        "one head of sixteen"
    );
    let alone = Host::of(engine_under(far, &all("far")), 3, &peer);
    let (by_far, _) = places(&alone, long, None);
    assert_eq!(
        places(&alone, short, None).0,
        by_far,
        "one head of thirty-two"
    );
    assert!(
        !by_near.is_empty() && !by_far.is_empty(),
        "each rule cuts a head"
    );
    assert_ne!(by_near, by_far, "two rules cut two lists");
    for (first, second) in [("far", "near"), ("near", "far")] {
        let bindings = format!(
            r#"{{"match":{{"model":"*","prompt_tokens":{{"min":48}}}},"profile":"{first}"}},{}"#,
            all(second)
        );
        let both = Host::of(engine_under(&format!("{near},{far}"), &bindings), 3, &peer);
        let (of_long, of_short) = if first == "far" {
            (&by_far, &by_near)
        } else {
            (&by_near, &by_far)
        };
        let stated = (of_long.clone(), Some(of_long.clone()));
        assert_eq!(
            places(&both, long, Some(&mut peer)),
            stated,
            "{first}: long"
        );
        let stated = (of_short.clone(), Some(of_short.clone()));
        assert_eq!(
            places(&both, short, Some(&mut peer)),
            stated,
            "{first}: short"
        );
    }
}

/// Nothing of a request that is not asked is made in the first half: no
/// header is read for it, whatever its name, and the host's engine makes
/// it once, in its own call. So it is while no session stands on the link,
/// for a request with no time to wait, and for one whose hard demand the
/// session's protocol does not state. A request that is asked is made for
/// its frame.
#[tokio::test(start_paused = true)]
async fn nothing_of_a_request_that_is_not_asked_is_made() {
    fn asked_with<'a>(host: &'a Host, headers: &'a dyn HeaderRead) -> PlaceRequest<'a> {
        PlaceRequest {
            headers,
            ..host.request()
        }
    }
    let carried = [(target::TARGET, "1")];
    // A controller that reads no demand: one is known ahead of the making.
    let mut old = Peer::speaking(1, 1);
    old.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &old);
    let demanding = target::Counted::of(&carried);
    let stated = PlaceRequest {
        demands: Demands {
            vision: true,
            ..Demands::default()
        },
        ..asked_with(&host, &demanding)
    };
    drop(host.ask(&stated).await);
    assert_eq!(demanding.every.get(), 0, "a demand no frame would state");
    assert!(poll(pin!(old.requests.next())).is_pending(), "nothing sent");

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(preset("consistent_hashing"), 3, &peer);
    let hurried = target::Counted::of(&carried);
    let (link, request) = (&host.link, asked_with(&host, &hurried));
    let no_wait = host
        .engine
        .place_asked(link, &host.objects, &request, Duration::from_nanos(999));
    drop(no_wait.await);
    assert_eq!(hurried.every.get(), 0, "no time the frame can state");

    let standing = target::Counted::of(&carried);
    let sent = host.frame(&mut peer, &asked_with(&host, &standing));
    assert_eq!(sent.named_worker, Some(1));
    let (named, every) = (standing.reads.get(), standing.every.get());
    assert!(every > named, "the request was made for its frame");

    peer.end_session().await;
    let away = target::Counted::of(&carried);
    let asked = host.ask(&asked_with(&host, &away)).await;
    assert_eq!(away.every.get(), 0, "nothing of the request was made");
    let placement = asked.place(&asked_with(&host, &away)).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    assert_eq!(placement.profile, "consistent_hashing");
    assert!(away.every.get() > 0, "the host's own call made it");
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

/// A frame states the key of the binding that takes its request: the
/// asking call keeps the word a controller's catalog says for its clients
/// ([`StageRegistry::keying_by_binding`]). Under a document that matches
/// by a prompt's size, a long prompt's rule reads `x-talk` and a short
/// prompt's reads `x-chat`. Each frame states the key of its own binding's
/// header: with the two values swapped, the two frames swap their keys. A
/// request that carries the other binding's header alone states no key.
#[tokio::test(start_paused = true)]
async fn the_frame_states_the_key_of_the_binding_that_takes_its_request() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk","x-chat"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"turns",
           "sessions":{"sticky_header":"x-talk"}},
          {"match":{"model":"*"},"profile":"turns",
           "sessions":{"sticky_header":"x-chat"}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().keying_by_binding();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    // A window of six: each of the case's six asks is given no answer, and
    // holds its credit while it waits.
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let host = Host::of(
        InProcess::new(spec.expect("the document validates")),
        3,
        &peer,
    );

    // The key the frame of a request of `tokens` prompt tokens states,
    // under an id of its own: each ask before it stays taken while it
    // waits.
    let ids = [7; 300];
    let mut asked = 0_u8;
    let mut key_of = |tokens: usize, headers: &dyn HeaderRead| {
        asked += 1;
        let id = char::from(asked).to_string();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids[..tokens]),
                ..Prompt::NONE
            },
            headers,
            request_id: Some(id.as_str()),
            ..host.request()
        };
        let facts = host.frame(&mut peer, &request).facts;
        let key = facts.expect("the request's facts").session_key;
        key.and_then(|key| key.form)
    };

    let stated = [("x-talk", "t-1"), ("x-chat", "c-1")];
    let (long, short) = (key_of(300, &stated), key_of(4, &stated));
    assert!(long.is_some() && short.is_some());
    assert_ne!(long, short, "each binding reads its own header");
    let swapped = [("x-talk", "c-1"), ("x-chat", "t-1")];
    assert_eq!((key_of(300, &swapped), key_of(4, &swapped)), (short, long));
    // The other binding's header is no key of a request.
    assert_eq!(key_of(300, &[("x-chat", "c-1")]), None);
    assert_eq!(key_of(4, &[("x-talk", "t-1")]), None);
}

/// A host that issues session ids issues one where it asks its controller
/// too: the asking call makes the request as the engine's own placing call
/// does. The frame states the issued id as its request's key, which a
/// controller pins by its clients' word
/// ([`StageRegistry::issuing_session_ids`]). The second half lends the
/// request a value of its own and is answered the same id: the
/// controller's placement names it as the request's routing value. The
/// request that brings the id back under the rule's header states the
/// same key, and one that is lent no value is asked no id and states
/// none.
#[tokio::test(start_paused = true)]
async fn an_asked_request_is_issued_one_session_id_at_both_halves() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*"},"profile":"turns",
           "sessions":{"sticky_header":"x-talk","issue_session_id":true}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin().issuing_session_ids();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    // A window of three: the first ask is answered, and each of the two
    // behind it is given no answer and holds its credit while it waits.
    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let host = Host::of(
        InProcess::new(spec.expect("the document validates")),
        3,
        &peer,
    );

    // The first half: the frame's key is the id its value was issued.
    let own = [("x-request-id", "request-7")];
    let first = IssuedSession::over(&own, "x-request-id");
    let stated = PlaceRequest {
        headers: &own,
        issued_session: Some(&first),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1]]);
    let (facts, asked) = host.asked(&mut peer, &stated, told).await;
    let key = facts.session_key.and_then(|key| key.form);
    assert!(key.is_some(), "the issued id is the frame's key");
    let id = first.id().expect("an issued id").to_owned();

    // The second half: a new value over the same own id, the same id.
    let second = IssuedSession::over(&own, "x-request-id");
    let stated = PlaceRequest {
        headers: &own,
        issued_session: Some(&second),
        ..host.request()
    };
    let placement = asked.place(&stated).expect("a placement");
    assert_eq!(
        (placement.profile, placement.routing_key),
        ("controller", Some(id.as_str()))
    );
    assert_eq!(second.id(), Some(id.as_str()));

    // The key the frame of a request with `headers` states, under an id of
    // its own.
    let mut asks = 1_u8;
    let mut key_of = |headers: &dyn HeaderRead| {
        asks += 1;
        let own_id = char::from(asks).to_string();
        let request = PlaceRequest {
            headers,
            request_id: Some(own_id.as_str()),
            ..host.request()
        };
        let facts = host.frame(&mut peer, &request).facts;
        let key = facts.expect("the request's facts").session_key;
        key.and_then(|key| key.form)
    };
    let back = [("x-talk", id.as_str())];
    assert_eq!(key_of(&back), key, "the id brought back");
    assert_eq!(key_of(&own), None, "a request lent no value is asked no id");
}

/// A pair's host: [`Host`] with its rows in two lists, the first half of
/// them its prefills and the rest its decodes, and its own word of a pair
/// beside them.
struct PairHost {
    host: Host,
    sides: usize,
    prefills: PublishedList,
    decodes: PublishedList,
    /// The host's encoders: its rows behind the pair's two lists.
    encoders: PublishedList,
    classes: PartnerClasses,
}

impl PairHost {
    /// A host of `sides` prefills and as many decodes, each prefill paired
    /// with the decode at its own place and with no other.
    fn new(sides: usize, peer: &Peer) -> Self {
        Self::with_encoders(sides, 0, peer)
    }

    /// [`Self::new`] with `encoders` encoders behind the pair's lists.
    fn with_encoders(sides: usize, encoders: usize, peer: &Peer) -> Self {
        Self::of(preset("round_robin"), sides, encoders, peer)
    }

    /// [`Self::with_encoders`] for a host of `engine`.
    fn of(engine: InProcess, sides: usize, encoders: usize, peer: &Peer) -> Self {
        let host = Host::of(engine, 2 * sides + encoders, peer);
        let (prefills, rest) = host.workers.split_at(sides);
        let (decodes, encoders) = rest.split_at(sides);
        let own: Vec<[u32; 1]> = (0..).take(sides).map(|place| [place]).collect();
        Self {
            sides,
            prefills: PublishedList::new(prefills.iter().cloned().collect()),
            decodes: PublishedList::new(decodes.iter().cloned().collect()),
            encoders: PublishedList::new(encoders.iter().cloned().collect()),
            classes: PartnerClasses::number(sides, own.iter().map(|own| &own[..])),
            host,
        }
    }

    /// The host with every prefill paired with every decode: a decode
    /// call's answer may name any of them behind a prefill.
    fn paired_with_all(mut self) -> Self {
        let all: Vec<u32> = (0..).take(self.sides).collect();
        let partners = (0..self.sides).map(|_| &all[..]);
        self.classes = PartnerClasses::number(self.sides, partners);
        self
    }

    /// The row of the encoder at `place`, and the encoder.
    fn encoder(&self, place: usize) -> (WorkerId, &Arc<dyn Worker>) {
        let at = 2 * self.sides + place;
        (self.host.rows[at], &self.host.workers[at])
    }

    /// The pair's lists with `admission` for the host's gate, every place
    /// open and none masked.
    fn lists<'a>(&'a self, admission: &'a dyn PairAdmission) -> PairLists<'a> {
        PairLists::of(
            self.prefills.lent(),
            self.decodes.lent(),
            &self.classes,
            admission,
        )
    }

    /// The pair's request over `lists`, under the id of one byte `id`.
    fn request<'a>(id: &'a str, lists: PairLists<'a>) -> PlaceRequest<'a> {
        PlaceRequest {
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists))
        }
    }

    /// The row of the prefill at `place`, and of the decode at `place`.
    fn rows(&self, place: usize) -> (WorkerId, WorkerId) {
        (self.host.rows[place], self.host.rows[self.sides + place])
    }

    /// The prefill at `place`, and the decode at `place`.
    fn workers(&self, place: usize) -> (&Arc<dyn Worker>, &Arc<dyn Worker>) {
        let (prefills, decodes) = (&self.host.workers, &self.host.workers[self.sides..]);
        (&prefills[place], &decodes[place])
    }
}

/// A pick of the pairs `rows` name, a prefill's row and a decode's, best
/// first, under one lease of two sides.
fn pairs_of(rows: &[(WorkerId, WorkerId)]) -> Answer {
    pairs_under(rows, &[proto::Side::Prefill, proto::Side::Decode])
}

/// [`pairs_of`] under the one lease's `sides` alone: the prefill's, of a
/// pair whose decode is sent later.
fn pairs_under(rows: &[(WorkerId, WorkerId)], sides: &[proto::Side]) -> Answer {
    let target = |(prefill, decode): &(WorkerId, WorkerId)| proto::Target {
        id: prefill.0,
        dp_rank: 0,
        pair: Some(proto::Pair {
            decode_id: decode.0,
            decode_dp_rank: 0,
        }),
    };
    let lease = |side: proto::Side| proto::Lease {
        id: LEASE,
        kind: proto::LeaseKind::Credit.into(),
        side: side.into(),
        dispatch_ttl_ms: SPAN_MS,
        ..proto::Lease::default()
    };
    Answer::Decision(proto::Decision {
        leases: sides.iter().copied().map(lease).collect(),
        outcome: Some(Told::Pick(proto::Pick {
            targets: rows.iter().map(target).collect(),
        })),
        trace: None,
    })
}

/// A pair's admission that holds back the prefill at one place and the
/// decode at another, and notes each place it was asked of.
#[derive(Debug)]
struct Gate {
    full: usize,
    no_room: usize,
    asked: RefCell<Vec<(&'static str, usize)>>,
}

impl PairAdmission for Gate {
    fn has_capacity(&self, prefill: usize) -> bool {
        self.asked.borrow_mut().push(("capacity", prefill));
        prefill != self.full
    }

    fn has_room(&self, decode: usize) -> bool {
        self.asked.borrow_mut().push(("room", decode));
        decode != self.no_room
    }
}

/// A controller's pair is placed on the host's own two objects, each
/// found in its own list by its record. The frame is a prefill's, and
/// states the workers the pair tried on either side by their records. The
/// placement names both workers by the host's own ids, its decode never
/// stands chosen, and each side's words ride the link under its record.
#[tokio::test(start_paused = true)]
async fn a_controllers_pair_is_placed_on_the_hosts_two_objects() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(3, &peer);
    let ((prefill, decode), (tried, _)) = (pair.rows(1), pair.workers(2));
    let tried = [worker_id(tried.as_ref()), WorkerId(5)];
    let stated = || PlaceRequest {
        attempt: 1,
        tried: &tried,
        decode_again: true,
        ..PairHost::request(ID, pair.lists(&Open))
    };
    let told = pairs_of(&[(prefill, decode), pair.rows(0)]);
    let (facts, asked) = pair.host.asked(&mut peer, &stated(), told).await;
    assert_eq!(facts.phase, i32::from(proto::Phase::Prefill));
    assert_eq!(facts.tried, [pair.rows(2).0 .0]);

    let mut placement = asked.place(&stated()).expect("a placement");
    let (worker, beside) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, beside));
    assert_eq!(
        (placement.id(), placement.decode_id()),
        (worker_id(worker.as_ref()), Some(worker_id(beside.as_ref())))
    );
    assert_eq!(
        (placement.profile, placement.decode_profile),
        ("controller", Some("controller"))
    );
    assert!(placement.owes_events() && !placement.decode_chosen());

    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let mut said = Vec::new();
    for _ in 0..4 {
        said.push(match report(&mut peer).await {
            Frame::Dispatched(sent) => ("sent", sent.side, u64::from(sent.target_index)),
            Frame::Completed(end) => ("ended", end.side, end.served),
            other => panic!("a word of neither kind: {other:?}"),
        });
    }
    let (first, second) = (proto::Side::Prefill.into(), proto::Side::Decode.into());
    let heard = [
        ("sent", first, 0),
        ("sent", second, 0),
        ("ended", second, decode.0),
        ("ended", first, prefill.0),
    ];
    assert_eq!(said, heard);
    assert!(silent(&mut peer));
}

/// A pair's target holds where the host's own word lets it through: what
/// the host states beside its lists crosses in no frame, and is read of
/// the answer's targets. A decode that is not ready, a prefill at its
/// limit, a decode with no room and a place the host's veto masks are
/// passed over. The admission is asked of a target's two places, and the
/// route's rule of both workers of a target the host lets through.
#[tokio::test(start_paused = true)]
async fn a_pairs_target_holds_where_the_hosts_own_word_lets_it_through() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(4, &peer);
    let gate = Gate {
        full: 1,
        no_room: 9,
        asked: RefCell::default(),
    };
    let told = pairs_of(&[pair.rows(0), pair.rows(1), pair.rows(2), pair.rows(3)]);
    let first = PairHost::request(ID, pair.lists(&gate));
    let (_, asked) = pair.host.asked(&mut peer, &first, told).await;

    trip(pair.workers(0).1);
    let ruled = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        ruled.borrow_mut().push(worker.url().to_owned());
        true
    };
    let again = PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request(
            ID,
            PairLists {
                prefill_stalled: &[2],
                ..pair.lists(&gate)
            },
        )
    };
    let mut placement = asked.place(&again).expect("a placement");
    let (worker, beside) = pair.workers(3);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    assert!(placement
        .decode
        .as_ref()
        .is_some_and(|placed| Arc::ptr_eq(placed, beside)));
    let gates = [
        ("capacity", 0),
        ("room", 0),
        ("capacity", 1),
        ("capacity", 3),
        ("room", 3),
    ];
    assert_eq!(*gate.asked.borrow(), gates);
    let urls = [pair.workers(0).0, worker, beside].map(|worker| worker.url().to_owned());
    assert_eq!(*ruled.borrow(), urls);
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("a dispatch");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 3));
}

/// A pair none of whose targets holds is given up whole, in one release,
/// and the host's engine decides it: a pair the host's classes do not
/// pair, a decode outside the places the host holds that side to, and a
/// decode the route's rule refuses hold for nothing.
#[tokio::test(start_paused = true)]
async fn a_pair_no_target_of_which_holds_is_given_up_and_the_host_decides() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(3, &peer);
    let across = (pair.rows(0).0, pair.rows(1).1);
    let told = pairs_of(&[across, pair.rows(1), pair.rows(2)]);
    let first = PairHost::request(ID, pair.lists(&Open));
    let (_, asked) = pair.host.asked(&mut peer, &first, told).await;

    let refused = pair.workers(2).1.url().to_owned();
    let admits = |worker: &dyn Worker| worker.url() != refused;
    let stated = || PlaceRequest {
        admits: Some(&admits),
        ..PairHost::request(
            ID,
            PairLists {
                decode_places: Some(&[0, 2]),
                ..pair.lists(&Open)
            },
        )
    };
    let own = pair
        .host
        .engine
        .place(&stated())
        .map(|placed| placed.profile);
    assert_ne!(own, Ok("controller"));
    let (placed, gave_up) = asked.place_saying(&stated());
    assert_eq!(placed.map(|placed| placed.profile), own);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld), "a pair's word");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );
}

/// Each word a pair's host states beside its lists refuses a target by
/// itself: the places its prefill side may take, those of its decode side,
/// a veto on the prefill's place, one on the decode's, a prefill at its
/// limit and a decode with no room. Behind each the pair's lease is
/// released whole, in one release, and the host's engine decides.
#[tokio::test(start_paused = true)]
async fn each_word_of_a_pairs_host_refuses_a_target_by_itself() {
    let mut peer = Peer::new(6);
    peer.read_hello().await;
    let pair = PairHost::new(2, &peer);
    let gate = |full, no_room| Gate {
        full,
        no_room,
        asked: RefCell::default(),
    };
    let (open, full, no_room) = (gate(9, 9), gate(1, 9), gate(9, 1));
    let lists = pair.lists(&open);
    let words = [
        PairLists {
            prefill_places: Some(&[0]),
            ..lists
        },
        PairLists {
            decode_places: Some(&[0]),
            ..lists
        },
        PairLists {
            prefill_stalled: &[1],
            ..lists
        },
        PairLists {
            decode_stalled: &[1],
            ..lists
        },
        pair.lists(&full),
        pair.lists(&no_room),
    ];
    let ids = ["\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}"];
    for (id, lists) in ids.into_iter().zip(words) {
        let stated = PairHost::request(id, lists);
        let told = pairs_of(&[pair.rows(1)]);
        let (_, asked) = pair.host.asked(&mut peer, &stated, told).await;
        let own = pair.host.engine.place(&stated);
        let own = own.map(|placed| placed.profile);
        assert_ne!(own, Ok("controller"), "ask {id:?}");
        let placed = asked.place(&stated).map(|placed| placed.profile);
        assert_eq!(placed, own, "ask {id:?}");
        assert_eq!(
            report(&mut peer).await,
            released_whole(Reason::CommitFailed),
            "ask {id:?}"
        );
    }
    assert!(silent(&mut peer));
}

/// The release of both sides of the answer's lease in one, under `reason`.
fn released_whole(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Unspecified.into(),
    })
}

/// An answer of the other kind than its request holds for nothing: a
/// single request answered a pair's targets, and a pair answered targets
/// that name no decode, are given up and decided by the host's engine.
#[tokio::test(start_paused = true)]
async fn an_answer_of_another_kind_than_its_request_is_given_up() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::new(2, &peer);
    let host = &pair.host;
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );

    let stated = PairHost::request("\u{2}", pair.lists(&Open));
    let told = pick_of(&[pair.rows(0).0]);
    let (_, asked) = host.asked(&mut peer, &stated, told).await;
    let own = host.engine.place(&stated).map(|placed| placed.profile);
    assert_eq!(asked.place(&stated).map(|placed| placed.profile), own);
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert!(silent(&mut peer));
}

/// Where an answer puts an encode request's items: the encoders `rows`
/// name, in the keys' order, or the one encoder that takes them as `one`.
fn placed_on(rows: &[WorkerId], one: bool) -> proto::EncodePlaced {
    let encoder = |row: &WorkerId| proto::Target {
        id: row.0,
        dp_rank: 0,
        pair: None,
    };
    proto::EncodePlaced {
        encoders: rows.iter().map(encoder).collect(),
        one,
    }
}

/// What a host says of an encoder that hands to the prefills of class 1.
const HANDS: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

/// An encode request's items go to the encoders the answer names beside
/// its pair, in the keys' order, each the host's own object in its encoder
/// list. The frame is the pair's one ask: it states the items, at the
/// encode phase. An answer by chunks names fewer encoders than keys, and
/// each takes a chunk of the items ([`EncodePlaced::runs`]): the host says
/// its encoders hand a prepared input on. Items that are references go as
/// one to an encoder the host says pushes and processes references itself.
/// Three lists with no item stated are asked as their pair, and their
/// placement names no encoder.
#[tokio::test(start_paused = true)]
async fn an_encode_requests_items_go_to_the_encoders_the_answer_names() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated = |id, lists, encode| PlaceRequest {
        request_id: Some(id),
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(lists))
    };
    let (told, beside) = (
        pairs_of(&[pair.rows(1)]),
        Some(placed_on(&[pair.encoder(1).0, pair.encoder(0).0], false)),
    );
    let with_items = stated(ID, three, Some(items));
    let (sent, asked) = host
        .asked_beside(&mut peer, &with_items, told, beside)
        .await;
    let said = sent
        .encode
        .map(|said| (said.keys.len(), said.one.is_some()));
    assert_eq!(said, Some((2, false)));
    let phase = sent.facts.map(|facts| facts.phase);
    assert_eq!(phase, Some(i32::from(proto::Phase::Encode)));
    let placement = asked.place(&with_items).expect("a placement");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 2);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(1).1));
    assert!(Arc::ptr_eq(&encoders[1], pair.encoder(0).1));
    assert!(!placement.encoders.one() && placement.owes_events());
    drop(placement);

    // An answer by chunks: one encoder that hands a prepared input on takes
    // both items, and not as one.
    let prepared = EncoderFacts {
        handoff: EncodeHandoff::PreparedInput,
        ..HANDS
    };
    let handing = [prepared; 2];
    let by_chunks = EncodeLists::of(lists, pair.encoders.lent(), &handing, &[1, 1]);
    let chunked = stated("\u{4}", by_chunks, Some(items));
    let (told, beside) = (
        pairs_of(&[pair.rows(0)]),
        Some(placed_on(&[pair.encoder(0).0], false)),
    );
    let (_, asked) = host.asked_beside(&mut peer, &chunked, told, beside).await;
    let placement = asked.place(&chunked).expect("a placement");
    let encoders = placement.encoders.workers();
    assert_eq!((encoders.len(), placement.encoders.one()), (1, false));
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    drop(placement);

    // References taken as one, on an encoder that pushes and processes them.
    let pushing = EncoderFacts {
        handoff: EncodeHandoff::Push,
        references: true,
        ..HANDS
    };
    let facts = [HANDS, pushing];
    let pushed = EncodeLists::of(lists, pair.encoders.lent(), &facts, &[1, 1]);
    let as_one = EncodeItems {
        one: Some(Identity::NONE),
        references: true,
        ..items
    };
    let with_one = stated("\u{2}", pushed, Some(as_one));
    let (told, beside) = (
        pairs_of(&[pair.rows(0)]),
        Some(placed_on(&[pair.encoder(1).0], true)),
    );
    let (sent, asked) = host.asked_beside(&mut peer, &with_one, told, beside).await;
    let said = sent
        .encode
        .map(|said| (said.one.is_some(), said.references));
    assert_eq!(said, Some((true, true)));
    let placement = asked.place(&with_one).expect("a placement");
    let encoders = placement.encoders.workers();
    assert_eq!((encoders.len(), placement.encoders.one()), (1, true));
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(1).1));
    drop(placement);

    let no_item = stated("\u{3}", three, None);
    let told = pairs_of(&[pair.rows(0)]);
    let (sent, asked) = host.asked_beside(&mut peer, &no_item, told, None).await;
    assert!(sent.encode.is_none(), "a pair's frame");
    let phase = sent.facts.map(|facts| facts.phase);
    assert_eq!(phase, Some(i32::from(proto::Phase::Prefill)));
    let placement = asked.place(&no_item).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(0).0));
    assert!(placement.encoders.workers().is_empty());
}

/// An encode request placed by its controller's answer says the
/// controller the encode side's dispatch where the answer is taken: once,
/// under the pair's lease and the index of the target taken, and ahead of
/// every word of the pair. Its items go out from there, and the
/// controller's file keeps the pair's lease while the encode runs. The
/// handle owes what it owed: the prefill's send is the next word, and a
/// placement let go unsent says the pair's release. Three lists with no
/// item stated say no such word, and neither does a pair's request: the
/// prefill's send is the first word of each.
#[tokio::test(start_paused = true)]
async fn an_encode_request_placed_by_its_answer_says_its_encode_out() {
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let side_of = |frame: Frame| {
        let Frame::Dispatched(said) = frame else {
            panic!("a dispatch: {frame:?}");
        };
        let side = proto::Side::try_from(said.side).expect("a side");
        (said.lease_id, said.target_index, side)
    };

    // Sent: the encode's word, then the prefill's own. The pick's second
    // target is the one that holds: its first names a decode's row for its
    // prefill.
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let request = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let off = (pair.rows(0).1, pair.rows(0).1);
    let told = pairs_of(&[off, pair.rows(1)]);
    let beside = Some(placed_on(&[pair.encoder(1).0, pair.encoder(0).0], false));
    let asked = pair.host.asked_beside(&mut peer, &request, told, beside);
    let (_, asked) = asked.await;
    let mut placement = asked.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(1).0));
    let out = side_of(report(&mut peer).await);
    assert_eq!(out, (LEASE, 1, proto::Side::Encode));
    assert!(silent(&mut peer), "said once, and no word of the pair yet");
    placement.sent(Side::Prefill);
    let sent = side_of(report(&mut peer).await);
    assert_eq!(sent, (LEASE, 1, proto::Side::Prefill));
    drop(placement);

    // Let go unsent: the encode's word, then the pair's release. The
    // handle still owed the prefill's dispatch.
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let request = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = pairs_of(&[pair.rows(0)]);
    let beside = Some(placed_on(&[pair.encoder(0).0, pair.encoder(1).0], false));
    let asked = pair.host.asked_beside(&mut peer, &request, told, beside);
    let (_, asked) = asked.await;
    let placement = asked.place(&request).expect("a placement");
    let out = side_of(report(&mut peer).await);
    assert_eq!(out, (LEASE, 0, proto::Side::Encode));
    drop(placement);
    assert_eq!(report(&mut peer).await, released_whole(Reason::Abandoned));

    // Three lists with no item stated, and a pair's two: no encode goes
    // out, and the prefill's send is the first word.
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let no_item = PlaceRequest {
        request_id: Some(ID),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let two = PairHost::request("\u{2}", lists);
    for request in [no_item, two] {
        let told = pairs_of(&[pair.rows(0)]);
        let asked = pair.host.asked_beside(&mut peer, &request, told, None);
        let (_, asked) = asked.await;
        let mut placement = asked.place(&request).expect("a placement");
        assert!(placement.encoders.workers().is_empty());
        placement.sent(Side::Prefill);
        let sent = side_of(report(&mut peer).await);
        assert_eq!(sent, (LEASE, 0, proto::Side::Prefill));
        placement.sent(Side::Decode);
        let sent = side_of(report(&mut peer).await);
        assert_eq!(sent, (LEASE, 0, proto::Side::Decode));
        let ok = || Outcome::reported(200, TransportClass::Ok);
        placement.ended(Side::Prefill, ok());
        placement.ended(Side::Decode, ok());
        for _ in 0..2 {
            assert!(matches!(report(&mut peer).await, Frame::Completed(_)));
        }
    }
}

/// Behind an encoder that does not hold no target is taken: the answer is
/// given up whole and the host's engine decides. What the host states
/// beside its encoders crosses in no frame, and is read of the encoders
/// the answer names: one outside the places the request may take, one a
/// veto of the host masks, one of another class than the pair's prefill,
/// one that states no end, one outside the encoder list, one that does not
/// process the references of items that are references, one that does not
/// push for items placed as one, and one that is not ready hold for
/// nothing. Neither does an answer of fewer encoders than keys whose
/// encoder hands no prepared input on.
#[tokio::test(start_paused = true)]
async fn behind_an_encoder_that_does_not_hold_no_target_is_taken() {
    let mut peer = Peer::new(9);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let host = &pair.host;
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let (first, second) = (pair.encoder(0).0, pair.encoder(1).0);
    let both = Some(placed_on(&[first, second], false));
    let open = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let other_class = EncoderFacts { class: 2, ..HANDS };
    let no_end = EncoderFacts { class: 0, ..HANDS };
    let references = EncodeItems {
        references: true,
        ..items
    };
    let as_one = EncodeItems {
        one: Some(Identity::NONE),
        ..items
    };
    // Each ask, under an id of its own: the lists as the host states them,
    // the items, and where the answer puts them.
    let asks = [
        (
            EncodeLists {
                encoders_places: Some(&[1]),
                ..open
            },
            items,
            both.clone(),
        ),
        (
            EncodeLists {
                encoders_stalled: &[0],
                ..open
            },
            items,
            both.clone(),
        ),
        (
            EncodeLists {
                facts: &[other_class, HANDS],
                ..open
            },
            items,
            both.clone(),
        ),
        (
            EncodeLists {
                facts: &[no_end; 2],
                prefill_classes: &[0, 0],
                ..open
            },
            items,
            both.clone(),
        ),
        (
            open,
            items,
            Some(placed_on(&[pair.rows(1).0, second], false)),
        ),
        (open, references, both.clone()),
        (open, as_one, Some(placed_on(&[second], true))),
        (open, items, Some(placed_on(&[first], false))),
        // The last ask: its second encoder is not ready from here on.
        (open, items, both.clone()),
    ];
    let ids = [
        "\u{1}", "\u{2}", "\u{3}", "\u{4}", "\u{5}", "\u{6}", "\u{7}", "\u{8}", "\u{9}",
    ];
    for (id, (three, items, beside)) in ids.into_iter().zip(asks) {
        if id == "\u{9}" {
            trip(pair.encoder(1).1);
        }
        let stated = PlaceRequest {
            request_id: Some(id),
            encode: Some(items),
            ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
        };
        let told = pairs_of(&[pair.rows(0)]);
        let (_, asked) = host.asked_beside(&mut peer, &stated, told, beside).await;
        let own = host.engine.place(&stated).map(|placed| placed.profile);
        assert_ne!(own, Ok("controller"), "ask {id:?}");
        let placed = asked.place(&stated).map(|placed| placed.profile);
        assert_eq!(placed, own, "ask {id:?}");
        assert_eq!(
            report(&mut peer).await,
            released_whole(Reason::CommitFailed),
            "ask {id:?}"
        );
    }
    assert!(silent(&mut peer));
}

/// A host's engine whose document binds an encode request's plan: its own
/// decision places such a request.
fn encoding() -> InProcess {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    engine_of(&document)
}

/// Facts or classes of another length than their list are the host's
/// mistake: its own engine declines a request with items for them, under
/// the column's name. Under a controller the host reads that decline word
/// for word, and its controller is asked nothing: facts longer than the
/// encoder list and shorter than it, classes longer than the prefill list
/// and shorter than it. The call does not ask such a request, and states
/// no cause. Where a column turns so across the wait, the answer is given
/// up, whatever it says: a pick, whose lease is released once as a commit
/// that failed, a shed and a queue. The call that says a word says that
/// no target held behind the pick, and none behind a refusal: the engine's
/// decline is that request's answer. Columns that fit are placed by the
/// answer, and so is a request whose items state no key, which reads
/// neither column: the host's own engine places both.
#[tokio::test(start_paused = true)]
async fn a_column_of_another_length_is_declined_as_the_hosts_engine_declines_it() {
    let mut peer = Peer::new(5);
    peer.read_hello().await;
    let pair = PairHost::of(encoding(), 2, 2, &peer);
    let host = &pair.host;
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let open = EncodeLists::of(
        pair.lists(&Open),
        pair.encoders.lent(),
        &[HANDS; 2],
        &[1, 1],
    );
    let facts = |facts| EncodeLists { facts, ..open };
    let classes = |prefill_classes| EncodeLists {
        prefill_classes,
        ..open
    };
    let stated = |id, three, items| PlaceRequest {
        request_id: Some(id),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = || {
        let beside = placed_on(&[pair.encoder(0).0], false);
        (pairs_of(&[pair.rows(0)]), Some(beside))
    };
    let wrong = [
        ("\u{1}", facts(&[HANDS; 3])),
        ("\u{2}", facts(&[HANDS; 1])),
        ("\u{3}", classes(&[1, 1, 1])),
        ("\u{4}", classes(&[1])),
    ];
    let column = |own: &Option<Unplaced>| {
        matches!(
            own,
            Some(Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: "encode-column",
                ..
            })
        )
    };
    for (id, three) in wrong {
        let stated = stated(id, three, items);
        let asked = host.ask(&stated).await;
        let unsent = poll(pin!(peer.requests.next())).is_pending();
        assert!(unsent, "ask {id:?}: no controller is asked");
        assert!(asked.unavailable().is_none(), "ask {id:?}: no cause");
        let own = host.engine.place(&stated).err();
        assert!(column(&own), "ask {id:?}: {own:?}");
        assert_eq!(asked.place(&stated).err(), own, "ask {id:?}");
        assert!(silent(&mut peer), "ask {id:?}");
    }

    // Asked over columns that fit, and stated again beside one that does
    // not: each answer is given up for the engine's decline.
    let fits = stated("\u{5}", open, items);
    let turned = stated("\u{5}", facts(&[HANDS; 3]), items);
    let own = host.engine.place(&turned).err();
    assert!(column(&own), "{own:?}");
    let (pick, beside) = told();
    let (_, asked) = host.asked_beside(&mut peer, &fits, pick, beside).await;
    let (placed, gave_up) = asked.place_saying(&turned);
    assert_eq!(placed.err(), own, "behind a pick");
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld), "a pick given up");
    assert_eq!(
        report(&mut peer).await,
        released_whole(Reason::CommitFailed)
    );
    let unpicked = |outcome| {
        Answer::Decision(proto::Decision {
            outcome: Some(outcome),
            ..proto::Decision::default()
        })
    };
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        ..proto::Shed::default()
    };
    let answers = [
        unpicked(Told::Shed(shed)),
        unpicked(Told::Queue(proto::Queue::default())),
    ];
    for told in answers {
        let (_, asked) = host.asked_beside(&mut peer, &fits, told, None).await;
        let (placed, gave_up) = asked.place_saying(&turned);
        assert_eq!(placed.err(), own, "behind a shed or a queue");
        // The engine's own decline is such a request's answer.
        assert_eq!(gave_up, None, "a refusal given up says no word");
    }
    assert!(silent(&mut peer), "one release: the pick's");

    let (told, beside) = told();
    let (_, asked) = host.asked_beside(&mut peer, &fits, told, beside).await;
    assert!(host.engine.place(&fits).is_ok());
    let placement = asked.place(&fits).expect("a placement");
    assert_eq!(placement.profile, "controller");
    assert_eq!(placement.encoders.workers().len(), 1);
    drop(placement);

    let no_key = stated("\u{6}", facts(&[HANDS; 3]), EncodeItems::default());
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked_beside(&mut peer, &no_key, told, None).await;
    assert!(host.engine.place(&no_key).is_ok());
    let placement = asked.place(&no_key).expect("a placement");
    assert_eq!(placement.profile, "controller");
    assert!(placement.encoders.workers().is_empty());
}

/// An encode request with items that names its worker is not asked: no
/// frame of the encode phase states the number, and the host's engine
/// holds the request's pair to that worker. Three lists with no item are
/// asked as their pair, whose frame states the number.
#[tokio::test(start_paused = true)]
async fn an_encode_request_that_names_its_worker_is_the_hosts_to_decide() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::of(preset("consistent_hashing"), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let headers = [(target::TARGET, "1")];
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let naming = |encode| PlaceRequest {
        headers: &headers,
        encode,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let with_items = PlaceRequest {
        request_id: Some(ID),
        ..naming(Some(items))
    };
    let asked = host.ask(&with_items).await;
    let unsent = poll(pin!(peer.requests.next())).is_pending();
    assert!(
        unsent,
        "an encode request that names its worker is not asked"
    );
    let placed =
        |placed: Placement<'_>| (placed.profile.to_owned(), placed.worker.url().to_owned());
    let own = host.engine.place(&with_items).map(placed);
    assert_eq!(asked.place(&with_items).map(placed), own);
    assert!(silent(&mut peer));

    let no_item = PlaceRequest {
        request_id: Some(ID),
        ..naming(None)
    };
    let sent = host.frame(&mut peer, &no_item);
    assert_eq!((sent.named_worker, sent.encode.is_none()), (Some(1), true));
}

/// The request of `pair` that asks its decode again.
fn again(pair: &PairHost) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: true,
        ..PairHost::request(ID, pair.lists(&Open))
    }
}

/// A host's engine whose document picks a pair's decode behind its prefill.
fn later() -> InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    engine_of(&document)
}

/// A pair that asks its decode again, under a document that picks the
/// decode behind the prefill, states the later decode over a session of
/// protocol 2 or later. Its answer comes under the prefill's lease alone,
/// and the decode it names stands chosen: its send books it, and the call
/// of a host's own engine refuses it by name. A controller of protocol 1
/// may predate the word, and is asked for both sides at once.
#[tokio::test(start_paused = true)]
async fn a_pair_states_its_later_decode_and_books_it_at_its_send() {
    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer);
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let (sent, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    assert!(sent.decode_later, "the frame states the later decode");
    let mut placement = asked.place(&request).expect("a placement");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode));
    assert!(placement.decode_chosen());
    let refused = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
    assert_eq!(placement.decode_again(&request), Err(refused));
    assert!(silent(&mut peer), "nothing is booked for the decode yet");

    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let mut said = Vec::new();
    for _ in 0..4 {
        said.push(match report(&mut peer).await {
            Frame::Dispatched(sent) => ("sent", sent.side, u64::from(sent.target_index)),
            Frame::Completed(end) => ("ended", end.side, end.served),
            other => panic!("a word of neither kind: {other:?}"),
        });
    }
    let (first, second) = (proto::Side::Prefill.into(), proto::Side::Decode.into());
    let (prefill, decode) = pair.rows(1);
    let heard = [
        ("sent", first, 0),
        ("sent", second, 0),
        ("ended", second, decode.0),
        ("ended", first, prefill.0),
    ];
    assert_eq!(said, heard);
    assert!(silent(&mut peer));

    let mut old = Peer::speaking(1, 1);
    old.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &old);
    let sent = pair.host.frame(&mut old, &again(&pair));
    assert!(!sent.decode_later, "protocol 1 may predate the word");
}

/// A host's engine whose document binds an encode request's plan and picks
/// its pair's decode behind the prefill.
fn encoding_later() -> InProcess {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    engine_of(&document)
}

/// An encode request states its later decode as its pair does. The word
/// rides the encode frame, the answer comes under the prefill's lease
/// alone with the items' encoder beside it, and the decode it names is
/// booked at its send. Items that hold the decode to the workers that take
/// images state no later decode: such a request is asked for both sides at
/// once.
#[tokio::test(start_paused = true)]
async fn an_encode_request_states_its_later_decode_as_its_pair_does() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(encoding_later(), 2, 2, &peer);
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated = |id, items| PlaceRequest {
        request_id: Some(id),
        decode_again: true,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let request = stated(ID, items);
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let beside = Some(placed_on(&[pair.encoder(0).0], false));
    let (sent, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    assert!(
        sent.decode_later,
        "the encode frame states the later decode"
    );
    assert!(sent.encode.is_some(), "an encode request's frame");
    let mut placement = asked.place(&request).expect("a placement");
    let (worker, decode) = pair.workers(1);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    // The placement said its encode out, under the prefill's lease, and
    // no word more.
    let Frame::Dispatched(out) = report(&mut peer).await else {
        panic!("the encode side's dispatch");
    };
    let encode = i32::from(proto::Side::Encode);
    assert_eq!((out.lease_id, out.side), (LEASE, encode));
    assert!(silent(&mut peer), "nothing is booked for the decode yet");

    placement.sent(Side::Prefill);
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let mut said = Vec::new();
    for _ in 0..4 {
        said.push(match report(&mut peer).await {
            Frame::Dispatched(sent) => ("sent", sent.side),
            Frame::Completed(end) => ("ended", end.side),
            other => panic!("a word of neither kind: {other:?}"),
        });
    }
    let (first, second) = (proto::Side::Prefill.into(), proto::Side::Decode.into());
    let heard = [
        ("sent", first),
        ("sent", second),
        ("ended", second),
        ("ended", first),
    ];
    assert_eq!(said, heard);
    assert!(silent(&mut peer));

    let images = EncodeItems {
        decode_images: true,
        ..items
    };
    let sent = host.frame(&mut peer, &stated("\u{2}", images));
    assert!(sent.encode.is_some(), "an encode request's frame");
    assert!(
        !sent.decode_later,
        "a decode held to images is asked with its prefill"
    );
}

/// A pair of `pair` placed by its controller's answer with its decode
/// chosen, the pair at place 0, and its prefill sent.
async fn chosen<'a>(
    pair: &'a PairHost,
    peer: &mut Peer,
    request: &PlaceRequest<'a>,
) -> Placement<'a> {
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
    let (_, asked) = pair.host.asked_beside(peer, request, told, None).await;
    let mut placement = asked.place(request).expect("a placement");
    assert!(placement.decode_chosen());
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(peer).await else {
        panic!("the prefill's dispatch");
    };
    placement
}

/// The release of the decode side of the answer's lease under `reason`.
fn released_decode(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Decode.into(),
    })
}

/// The name a call out of turn is refused by.
fn out_of_turn(refused: DecodeRefused) -> Unplaced {
    Unplaced::Refused(DecisionRefused::Decode(refused))
}

/// A pair's decode call goes over the link in two halves, and takes the
/// first decode of its answer that holds. The frame names the lease, states
/// no later decode and is its first ask's otherwise. Between the halves
/// the decode stands chosen for nobody, and a second first half is refused
/// by name with nothing sent. A decode that is not ready and a target of
/// another prefill are passed over, and the decode's send names the target
/// taken.
#[tokio::test(start_paused = true)]
async fn a_pairs_decode_call_takes_the_first_decode_that_holds() {
    fn crosses_threads<T: Send>(value: T) -> T {
        value
    }
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;

    let ask = crosses_threads(placement.decode_asked(&host.objects, &request, WAIT));
    assert!(!placement.decode_chosen(), "the call is out");
    let (prefill, other) = (pair.rows(0).0, pair.rows(1).0);
    let (first, second) = (pair.rows(1).1, pair.rows(2).1);
    let picked = [(prefill, second), (other, first), (prefill, first)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    trip(pair.workers(2).1);
    let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
    assert_eq!((sent.decode_of, sent.decode_later), (Some(LEASE), false));
    let phase = sent.facts.map(|facts| facts.phase);
    assert_eq!(phase, Some(i32::from(proto::Phase::Prefill)));
    let twice = placement.decode_asked(&host.objects, &request, WAIT).await;
    let refused = out_of_turn(DecodeRefused::DecodeStands);
    assert_eq!(placement.decode_placed(twice, &request), Err(refused));
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );

    let asked = crosses_threads(asked);
    placement.decode_placed(asked, &request).expect("a decode");
    let taken = pair.workers(1).1;
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, taken) && !placement.decode_chosen());
    assert_eq!(placement.decode_id(), Some(worker_id(taken.as_ref())));
    placement.sent(Side::Decode);
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!(
        (sent.lease_id, sent.side, sent.target_index),
        (LEASE, side, 2)
    );
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the decode's end");
    };
    assert_eq!((end.side, end.served), (side, first.0));
    assert!(silent(&mut peer));
}

/// An encode request asks its pair's decode again over the link as a pair
/// does. The call's frame names the lease and states no item, the second
/// half takes the answer's decode over the request's own three lists, and
/// the placement keeps the encoder its first answer named.
#[tokio::test(start_paused = true)]
async fn an_encode_requests_decode_call_states_no_item() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(encoding_later(), 2, 2, &peer).paired_with_all();
    let host = &pair.host;
    let lists = pair.lists(&Open);
    let three = EncodeLists::of(lists, pair.encoders.lent(), &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        request_id: Some(ID),
        decode_again: true,
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Prefill]);
    let beside = Some(placed_on(&[pair.encoder(0).0], false));
    let (_, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    let mut placement = asked.place(&request).expect("a placement");
    assert!(placement.decode_chosen());
    let Frame::Dispatched(out) = report(&mut peer).await else {
        panic!("the encode side's dispatch");
    };
    assert_eq!(out.side, i32::from(proto::Side::Encode));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let picked = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (sent, asked) = host.answered(&mut peer, ask, told, None).await;
    assert_eq!((sent.decode_of, sent.decode_later), (Some(LEASE), false));
    assert!(sent.encode.is_none(), "a decode call states no item");
    placement.decode_placed(asked, &request).expect("a decode");
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, pair.workers(1).1));
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(0).1));
    placement.sent(Side::Decode);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!((sent.lease_id, sent.side), (LEASE, side));
    assert!(silent(&mut peer));
}

/// An answer's workers are found in lists too long to walk as in short
/// ones, each at its own place. An encode request's pair is found where
/// the host's classes pair one prefill with one decode, and its encoder
/// where the host's facts let one place alone hand to that prefill. Its
/// decode call's decode is found where the classes pair the sent prefill
/// with one decode more. A single request's worker is found in its list,
/// and one that left the list is passed over.
#[tokio::test(start_paused = true)]
async fn an_answers_workers_are_found_in_lists_too_long_to_walk() {
    // Three workers more than the longest list a cell walks.
    const LONG: usize = WALKED + 3;
    let mut peer = Peer::speaking(3, 2);
    peer.read_hello().await;
    // The prefill at place 18 pairs with the decodes at places 3 and 18, and
    // every other prefill with the decode at its own place. The encoder at
    // place 17 alone hands to the prefills' class.
    let mut pair = PairHost::of(encoding_later(), LONG, LONG, &peer);
    let partners = |place: u32| match place {
        18 => vec![3, 18],
        own => vec![own],
    };
    let partners: Vec<Vec<u32>> = (0..).take(LONG).map(partners).collect();
    pair.classes = PartnerClasses::number(LONG, partners.iter().map(|own| &own[..]));
    let mut facts = [EncoderFacts { class: 2, ..HANDS }; LONG];
    facts[17] = HANDS;
    let host = &pair.host;
    let three = EncodeLists::of(pair.lists(&Open), pair.encoders.lent(), &facts, &[1; LONG]);
    let keys = [Identity::NONE];
    let request = PlaceRequest {
        request_id: Some(ID),
        decode_again: true,
        encode: Some(EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        }),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let told = pairs_under(&[pair.rows(18)], &[proto::Side::Prefill]);
    let beside = Some(placed_on(&[pair.encoder(17).0], false));
    let (_, asked) = host.asked_beside(&mut peer, &request, told, beside).await;
    let mut placement = asked.place(&request).expect("a placement");
    let (worker, decode) = pair.workers(18);
    assert!(Arc::ptr_eq(&placement.worker, worker));
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, decode) && placement.decode_chosen());
    let encoders = placement.encoders.workers();
    assert_eq!(encoders.len(), 1);
    assert!(Arc::ptr_eq(&encoders[0], pair.encoder(17).1));
    placement.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let picked = [(pair.rows(18).0, pair.rows(3).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.decode_placed(asked, &request).expect("a decode");
    let placed = placement.decode.as_ref().expect("a pair's decode");
    assert!(Arc::ptr_eq(placed, pair.workers(3).1));
    drop(placement);

    let single = Host::new(LONG, &peer);
    let first = PlaceRequest {
        request_id: Some("\u{2}"),
        ..single.request()
    };
    let told = pick_of(&[single.rows[LONG - 1], single.rows[17]]);
    let (_, asked) = single.asked(&mut peer, &first, told).await;
    // The list as it stands now: its last worker left across the wait.
    let now = PublishedList::new(single.workers[..LONG - 1].iter().cloned().collect());
    let again = PlaceRequest {
        request_id: Some("\u{2}"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(now.lent()))
    };
    let placement = asked.place(&again).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &single.workers[17]));
    assert_eq!(placement.profile, "controller");
}

/// With no decode taken the first decision's decode stays the placement's.
/// Behind a refusal and a decision that placed nobody it stands chosen
/// again, and its send books it. Behind a frame that left with no answer
/// read, and behind a pick none of whose decodes holds, the side is given
/// up: what the pick issued is released by name, the send says nothing,
/// and a second call is refused. The pick alone says a word beside the
/// second half's answer: no target of it held.
#[tokio::test(start_paused = true)]
async fn a_decode_call_that_takes_no_decode_leaves_the_first_decisions() {
    let shed = proto::Shed {
        reason: proto::ShedReason::Saturated.into(),
        emptied_by: "capacity".to_owned(),
        retry_after_secs: 3,
        ..proto::Shed::default()
    };
    let shed = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    });
    let saturated = Unplaced::Shed {
        reason: ShedReason::Saturated,
        emptied_by: "controller",
        retry_after_secs: 3,
        side: None,
    };
    // What the call is answered, what its second half says, and whether
    // the decode stands chosen again. The last answer is a pick.
    let busy = Answer::Busy(proto::Busy::default());
    let cases = [
        (Some(busy), Unplaced::NoWorkers, true),
        (Some(shed), saturated, true),
        (None, Unplaced::NoWorkers, false),
        (None, Unplaced::NoWorkers, false),
    ];
    for (at, (told, unplaced, stands)) in cases.into_iter().enumerate() {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = chosen(&pair, &mut peer, &request).await;
        let ask = placement.decode_asked(&host.objects, &request, WAIT);
        let picks = at == 3;
        let told = told.or_else(|| {
            let other = (pair.rows(0).0, pair.rows(1).1);
            picks.then(|| pairs_under(&[other], &[proto::Side::Decode]))
        });
        let asked = match told {
            Some(told) => host.answered(&mut peer, ask, told, None).await.1,
            None => {
                let late = timeout(PATIENCE, ask).await.expect("the wait ends the ask");
                assert!(poll(pin!(peer.requests.next())).is_ready(), "it was sent");
                late
            }
        };
        if picks {
            trip(pair.workers(1).1);
        }
        let word = picks.then_some(GivenUp::NoTargetHeld);
        let said = placement.decode_placed_saying(asked, &request);
        assert_eq!(said, (Err(unplaced), word), "{at}");
        if picks {
            let given_back = released_decode(Reason::CommitFailed);
            assert_eq!(report(&mut peer).await, given_back);
        }
        assert_eq!(placement.decode_chosen(), stands, "{at}");
        let kept = placement.decode.as_ref().expect("a pair's decode");
        assert!(Arc::ptr_eq(kept, pair.workers(0).1), "{at}");
        if !stands {
            let twice = placement.decode_asked(&host.objects, &request, WAIT).await;
            let refused = out_of_turn(DecodeRefused::DecodeStands);
            assert_eq!(placement.decode_placed(twice, &request), Err(refused));
        }
        placement.sent(Side::Decode);
        if stands {
            let Frame::Dispatched(sent) = report(&mut peer).await else {
                panic!("the decode's dispatch");
            };
            let side = i32::from(proto::Side::Decode);
            assert_eq!((sent.side, sent.target_index), (side, 0), "{at}");
        }
        assert!(silent(&mut peer), "{at}");
    }
}

/// A decode call's pick held past its side's dispatch deadline is not
/// taken, whatever its decodes hold. The side the call issued is released
/// by name, as abandoned, and given up: the first decision's decode stays,
/// its send says nothing, and a second call is refused. The deadline's
/// test stands ahead of the targets' walk: a late pick none of whose
/// decodes holds reads abandoned too. It stands behind the turn's read: a
/// late answer out of turn is given back as a failed commit and refused
/// by name. A span of zero is past at once, so the case waits for nothing.
/// The word beside the second half's answer is the deadline's for both
/// picks in turn, and none for the one out of turn.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_pick_held_past_its_deadline_is_given_up() {
    // Whether the pick's decode holds, and whether the first decision's
    // decode is sent between the halves, which puts the call out of turn.
    let rounds = [(true, false), (false, false), (true, true)];
    for (at, (holds, sent_between)) in rounds.into_iter().enumerate() {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = chosen(&pair, &mut peer, &request).await;
        let ask = placement.decode_asked(&host.objects, &request, WAIT);
        let other = (pair.rows(0).0, pair.rows(1).1);
        let late = spanning(pairs_under(&[other], &[proto::Side::Decode]), 0);
        let (_, asked) = host.answered(&mut peer, ask, late, None).await;
        if !holds {
            trip(pair.workers(1).1);
        }
        if sent_between {
            placement.sent(Side::Decode);
            assert!(silent(&mut peer), "a send between the halves is silent");
        }
        let (unplaced, reason, word) = if sent_between {
            let stands = out_of_turn(DecodeRefused::DecodeStands);
            (stands, Reason::CommitFailed, None)
        } else {
            let late = Some(GivenUp::PastDeadline);
            (Unplaced::NoWorkers, Reason::Abandoned, late)
        };
        let said = placement.decode_placed_saying(asked, &request);
        assert_eq!(said, (Err(unplaced), word), "{at}");
        assert_eq!(report(&mut peer).await, released_decode(reason), "{at}");
        assert!(!placement.decode_chosen(), "{at}");
        let kept = placement.decode.as_ref().expect("a pair's decode");
        assert!(Arc::ptr_eq(kept, pair.workers(0).1), "{at}");
        if !sent_between {
            let twice = placement.decode_asked(&host.objects, &request, WAIT).await;
            let refused = out_of_turn(DecodeRefused::DecodeStands);
            assert_eq!(placement.decode_placed(twice, &request), Err(refused));
            placement.sent(Side::Decode);
        }
        assert!(silent(&mut peer), "{at}");
    }
}

/// A frame that did not leave keeps the decode chosen: a wait of zero, a
/// link no session stands on and a session that may predate the call's
/// word send nothing. An answer dropped unplaced releases by name what its
/// pick issued and leaves the side given up. A pair asked for both sides
/// at once has no decode call: its first half asks nothing and its second
/// refuses it by name.
#[tokio::test(start_paused = true)]
async fn a_decode_call_that_does_not_leave_keeps_the_decode_chosen() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let no_wait = placement.decode_asked(&host.objects, &request, Duration::ZERO);
    let no_wait = no_wait.await;
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(no_wait, &request), untaken);
    assert!(placement.decode_chosen(), "no frame left");

    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    drop(asked);
    assert_eq!(report(&mut peer).await, released_decode(Reason::Abandoned));
    assert!(!placement.decode_chosen(), "the side is given up");
    placement.sent(Side::Decode);
    assert!(silent(&mut peer), "a side given up says nothing");

    let mut away = Peer::speaking(1, 2);
    away.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &away).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut away, &request).await;
    away.end_session().await;
    let asked = placement.decode_asked(&host.objects, &request, WAIT).await;
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(placement.decode_chosen(), "no session took a frame");

    let mut older = Peer::speaking(1, 2);
    older.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &older).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut older, &request).await;
    // The link's next session is welcomed on a protocol below 2.
    drop(older.redial(1));
    older.read_hello().await;
    let asked = placement.decode_asked(&host.objects, &request, WAIT).await;
    assert!(
        poll(pin!(older.requests.next())).is_pending(),
        "nothing sent"
    );
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(placement.decode_chosen(), "the word may be unread there");

    let mut whole = Peer::new(1);
    whole.read_hello().await;
    let pair = PairHost::new(2, &whole);
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.asked_beside(&mut whole, &request, told, None).await;
    let mut placement = asked.place(&request).expect("a placement");
    placement.sent(Side::Prefill);
    let asked = placement.decode_asked(&host.objects, &request, WAIT).await;
    assert!(
        poll(pin!(whole.requests.next())).is_pending(),
        "nothing sent"
    );
    let refused = out_of_turn(DecodeRefused::NotChosen);
    assert_eq!(placement.decode_placed(asked, &request), Err(refused));
}

/// The session that takes a decode call's frame is the one asked whether
/// its controller may predate the call's word. A session welcomed below
/// protocol 2 that takes over between the first half and its wait is sent
/// nothing: the link reads its protocol under the lock that queues the
/// frame. No lease is issued there, and the decode stands chosen. The link
/// answers any caller's frame that names a lease the same.
#[tokio::test(start_paused = true)]
async fn a_session_that_takes_over_ahead_of_the_wait_is_sent_no_decode_call() {
    use crate::service::client::{DecisionUnavailable as Unavailable, Error};

    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    // The frame is written over a session of protocol 2. The link's next
    // session is welcomed below it, ahead of the frame's queueing.
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    drop(peer.redial(1));
    peer.read_hello().await;
    let asked = ask.await;
    assert!(
        poll(pin!(peer.requests.next())).is_pending(),
        "nothing sent"
    );
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(placement.decode_chosen(), "the frame did not leave");

    let named = proto::DecideRequest {
        decode_of: Some(LEASE),
        ..host.frame(&mut peer, &request)
    };
    let refused = host.link.ask(named, WAIT).await;
    assert!(
        matches!(
            refused,
            Err(Unavailable::Unsent(Error::OutOfRange("decode_of")))
        ),
        "{refused:?}"
    );
}

/// A session that ends under a decode call gives the side up, though its
/// frame never left. The link answers such an end as it answers one that
/// cut a frame's answer, behind which an issue may stand: the call cannot
/// tell the two apart.
#[tokio::test(start_paused = true)]
async fn a_session_that_ends_under_a_decode_call_gives_the_side_up() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    // The frame is written, and the session ends ahead of its queueing.
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    peer.end_session().await;
    let asked = ask.await;
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(!placement.decode_chosen(), "the side is given up");
}

/// A decode call's answer is its own placement's. Another placement
/// refuses it by name and stands as it stood. The pick the answer holds is
/// released by name, as one dropped unplaced, and its own placement's side
/// is given up.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_answer_is_refused_by_another_placement() {
    let mut peer = Peer::speaking(3, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut asking = chosen(&pair, &mut peer, &request).await;
    // Another placement of the host, under a lease of its own.
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let Answer::Decision(mut told) = told else {
        panic!("a pick is a decision");
    };
    told.leases[0].id = LEASE + 1;
    let told = Answer::Decision(told);
    let (_, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    let mut other = asked.place(&request).expect("a placement");
    other.sent(Side::Prefill);
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the prefill's dispatch");
    };

    let ask = asking.decode_asked(&host.objects, &request, WAIT);
    let picked = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let refused = out_of_turn(DecodeRefused::NoLease);
    let said = other.decode_placed_saying(asked, &request);
    assert_eq!(said, (Err(refused), None), "a refusal by name says no word");
    assert_eq!(report(&mut peer).await, released_decode(Reason::Abandoned));
    assert!(other.decode_chosen(), "it stands as it stood");
    assert!(!asking.decode_chosen(), "its own side is given up");
    assert!(silent(&mut peer));
}

/// The two answers a host keeps of `pair`'s pair ([`PlacedPair`]): placed
/// by its controller's answer with its decode chosen, and its prefill
/// sent. What the request `stated` rides the decode's answer.
async fn answers_of<'a>(
    pair: &'a PairHost,
    peer: &mut Peer,
    request: &PlaceRequest<'a>,
    stated: Stated,
) -> PlacedPair {
    let placement = chosen(pair, peer, request).await;
    PlacedPair::by_engine(placement, stated).expect("a pair's two answers")
}

/// The first door of an answer a host keeps ([`Placed::decode_asked`])
/// opens for a decode that stands chosen and was not sent, and for no
/// other. An answer of the host's own pick, a decode the engine booked
/// with its prefill and a side a guard took are each answered none, and
/// their `ask` is not called.
#[tokio::test(start_paused = true)]
async fn an_answers_first_door_opens_for_a_decode_owed_a_call_alone() {
    fn unasked(answer: &Placed) -> bool {
        let ask = |_: &PlacementSide, _: Stated| panic!("no call is owed");
        answer.decode_asked(ask).is_none()
    }
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let own = Placed::from(Arc::clone(pair.workers(0).1));
    assert!(unasked(&own), "an answer of the host's own pick");

    // A side a guard took: the decode went out, and its send booked it.
    let request = again(&pair);
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let sent = answers.decode.sent(answers.decode.ahead(None));
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    assert!(!answers.decode.keeps_side() && unasked(&answers.decode));
    drop((sent, answers));

    // A decode the engine booked with its prefill, under a document that
    // asks no decode again.
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(paired(), 2, 0, &peer);
    let request = PairHost::request(ID, pair.lists(&Open));
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = pair.host.asked(&mut peer, &request, busy).await;
    let placement = asked.place(&request).expect("the host's own placement");
    let answers = PlacedPair::by_engine(placement, Stated::nothing()).expect("two answers");
    assert!(answers.decode.keeps_side() && unasked(&answers.decode));
}

/// The first door lets the side's lock go before the host waits: with its
/// future held and not awaited, the answer's send answers. That send says
/// nothing of the decode, since the call's turn stays taken.
#[tokio::test(start_paused = true)]
async fn an_answers_first_door_holds_no_lock_across_the_wait() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &request, WAIT))
        .expect("a call is owed");
    let sent = answers.decode.sent(answers.decode.ahead(None));
    assert!(sent.counts(pair.workers(0).1) && !answers.decode.keeps_side());
    assert!(
        silent(&mut peer),
        "a send behind the first half says nothing"
    );
    drop(ask);
    assert!(
        silent(&mut peer),
        "a future that was not awaited sent no frame"
    );
}

/// The second door of an answer a host keeps ([`Placed::decode_placed`])
/// runs `place` between the halves, where the decode stands chosen for
/// nobody, and moves the answer as the engine's own call does: the guard
/// onto the decode the controller named, with the answer's side and what
/// the request stated. The moved decode's send books it. A second half
/// that takes the worker the guard counts answers none, with the guard as
/// it came and the side where it was.
#[tokio::test(start_paused = true)]
async fn an_answers_second_door_places_between_the_halves_and_moves_the_answer() {
    let stated = Stated::of_limit(Some(7));
    for moves in [true, false] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let answers = answers_of(&pair, &mut peer, &request, stated).await;
        let ahead = answers.decode.ahead(None);
        let ask = answers.decode.decode_asked(|side, kept| {
            assert_eq!(kept, stated, "{moves}");
            side.decode_asked(&host.objects, &request, WAIT)
        });
        let ask = ask.expect("a call is owed");
        let named = if moves { 1 } else { 0 };
        let picked = [(pair.rows(0).0, pair.rows(named).1)];
        let told = pairs_under(&picked, &[proto::Side::Decode]);
        let (_, asked) = host.answered(&mut peer, ask, told, None).await;
        let (moved, guard) = answers.decode.decode_placed(ahead, |side, kept, _| {
            assert!(!side.decode_chosen(), "the call is out: {moves}");
            assert_eq!(kept, stated, "{moves}");
            side.decode_placed(asked, &request).ok()
        });
        let taken = pair.workers(named).1;
        assert!(guard.counts(taken), "{moves}");
        assert_eq!(moved.is_some(), moves);
        let answer = moved.as_ref().unwrap_or(&answers.decode);
        assert!(Arc::ptr_eq(answer.worker(), taken) && answer.keeps_side());
        assert_eq!(answer.stated(), stated, "what the request stated is kept");
        assert_eq!(
            answers.decode.keeps_side(),
            !moves,
            "the side moved with it"
        );
        let sent = answer.sent(guard);
        let Frame::Dispatched(said) = report(&mut peer).await else {
            panic!("the decode's dispatch: {moves}");
        };
        let side = i32::from(proto::Side::Decode);
        assert_eq!((said.lease_id, said.side), (LEASE, side), "{moves}");
        assert!(sent.counts(taken) && !answer.keeps_side(), "{moves}");
    }
}

/// A second door behind a send places nothing. The first decision's
/// decode went out across the wait, so a guard took the answer's side:
/// `place` is not called, the answer the host waited for falls with it,
/// and the controller hears what that answer issued released by name.
#[tokio::test(start_paused = true)]
async fn an_answers_second_door_behind_a_send_releases_what_was_issued() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let answers = answers_of(&pair, &mut peer, &request, Stated::nothing()).await;
    let ask = answers
        .decode
        .decode_asked(|side, _| side.decode_asked(&host.objects, &request, WAIT))
        .expect("a call is owed");
    let picked = [(pair.rows(0).0, pair.rows(1).1)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let sent = answers.decode.sent(answers.decode.ahead(None));
    assert!(
        silent(&mut peer),
        "a send behind the first half says nothing"
    );

    let place = move |_: &mut PlacementSide, _: Stated, _: &WorkerLoadGuard| {
        drop(asked);
        panic!("no side to place on")
    };
    let (moved, sent) = answers.decode.decode_placed(sent, place);
    assert!(moved.is_none() && sent.counts(pair.workers(0).1));
    let given_back = released_decode(Reason::Abandoned);
    assert_eq!(report(&mut peer).await, given_back, "the answer fell");
    assert!(silent(&mut peer));
}

/// What a decode call's answer issued is given back by name where the
/// call cannot take it. An answer that cannot be read as a decode call's
/// gives back the decode side alone, as late, and the side is given up. A
/// pick that meets a prefill ended between the halves, or a decode sent
/// between them, is refused by the name the call in process is refused
/// by, and released. A send between the halves says nothing and ends the
/// call, and the decode's own end behind it says nothing.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_answer_that_cannot_be_taken_is_given_back() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    // Both sides' leases are no answer of a decode call.
    let told = pairs_of(&[pair.rows(0)]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    let late = released_decode(Reason::LateDecision);
    assert_eq!(report(&mut peer).await, late);
    let untaken = Err(Unplaced::NoWorkers);
    assert_eq!(placement.decode_placed(asked, &request), untaken);
    assert!(!placement.decode_chosen() && silent(&mut peer));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.ended(Side::Prefill, Outcome::reported(200, TransportClass::Ok));
    let Frame::Completed(_) = report(&mut peer).await else {
        panic!("the prefill's end");
    };
    let gone = out_of_turn(DecodeRefused::NoLease);
    assert_eq!(placement.decode_placed(asked, &request), Err(gone));
    let given_back = released_decode(Reason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_back);
    assert!(silent(&mut peer));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.sent(Side::Decode);
    assert!(silent(&mut peer), "a send between the halves says nothing");
    let sent = out_of_turn(DecodeRefused::DecodeStands);
    assert_eq!(placement.decode_placed(asked, &request), Err(sent));
    assert_eq!(report(&mut peer).await, given_back);
    assert!(!placement.decode_chosen() && silent(&mut peer));
    placement.ended(Side::Decode, Outcome::reported(200, TransportClass::Ok));
    assert!(
        silent(&mut peer),
        "the side owes nothing: its end says nothing"
    );
}

/// The call of a pair's decode side stands in the same two halves, and the
/// order of that side's own call holds across them: a prefill's end that
/// waits for the decode side's word is said behind the decode the call
/// took. The prefill side has no decode call. The side's second half says
/// the word beside its answer as the placement's does: a pick none of
/// whose decodes holds is given up through it.
#[tokio::test(start_paused = true)]
async fn a_pairs_decode_side_asks_its_decode_in_two_halves() {
    fn crosses_threads<T: Send>(value: T) -> T {
        value
    }
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let placement = chosen(&pair, &mut peer, &request).await;
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    assert!(decode.decode_chosen());

    let asked = prefill.decode_asked(&host.objects, &request, WAIT).await;
    let refused = out_of_turn(DecodeRefused::NotChosen);
    assert_eq!(prefill.decode_placed(asked, &request).err(), Some(refused));
    let ended = Outcome::reported(200, TransportClass::Ok);
    prefill.side_end().reported(ended);
    drop(prefill);
    assert!(silent(&mut peer), "the prefill's end waits for the decode");

    let ask = crosses_threads(decode.decode_asked(&host.objects, &request, WAIT));
    assert!(!decode.decode_chosen(), "the call is out");
    let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    assert!(
        silent(&mut peer),
        "the prefill's end waits across the halves"
    );
    let taken = decode.decode_placed(asked, &request).expect("a decode");
    assert!(Arc::ptr_eq(&taken, pair.workers(1).1));
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end, behind the decode the call took");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));
    decode.sent();
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch");
    };
    let side = i32::from(proto::Side::Decode);
    assert_eq!((sent.side, sent.target_index), (side, 0));

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let placement = chosen(&pair, &mut peer, &request).await;
    let (_prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    let ask = decode.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[(pair.rows(0).0, pair.rows(1).1)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    trip(pair.workers(1).1);
    let (untaken, word) = decode.decode_placed_saying(asked, &request);
    assert_eq!(untaken.err(), Some(Unplaced::NoWorkers));
    assert_eq!(word, Some(GivenUp::NoTargetHeld), "through the side's form");
    let given_back = released_decode(Reason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_back);
}

/// A decode call says a word beside its second half's answer of a pick it
/// gave back in its turn, and of no other answer. A decode taken, a frame
/// that did not leave, the controller's refusal, a decision that placed
/// nobody, an answer that was lost and a placement the host's own engine
/// made each say none. So does a call refused by name that held a pick:
/// the decode's send between the halves put it out of turn, what the pick
/// issued is given back, and the refusal names why.
#[tokio::test(start_paused = true)]
async fn every_other_answer_of_a_decode_call_says_no_word() {
    let busy = || Answer::Busy(proto::Busy::default());
    let queue = || {
        Answer::Decision(proto::Decision {
            outcome: Some(Told::Queue(proto::Queue::default())),
            ..proto::Decision::default()
        })
    };
    // Each road, what its second half answers, and whether the decode
    // stands chosen behind it: three roads answer one value, and that
    // word holds each to its own branch. A road that is told no answer
    // waits its ask out.
    let roads = [
        ("a decode taken", Ok(()), false),
        ("no frame left", Err(Unplaced::NoWorkers), true),
        ("the controller's refusal", Err(Unplaced::NoWorkers), true),
        ("a decision that placed nobody", Err(Unplaced::Queued), true),
        ("an answer lost", Err(Unplaced::NoWorkers), false),
        (
            "out of turn with a pick",
            Err(out_of_turn(DecodeRefused::DecodeStands)),
            false,
        ),
        ("the host's own engine", Ok(()), false),
    ];
    for (road, answer, chosen_behind) in roads {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let mut placement = if road == "the host's own engine" {
            let (_, asked) = host.asked(&mut peer, &request, busy()).await;
            let mut own = asked.place(&request).expect("the host's own placement");
            own.sent(Side::Prefill);
            own
        } else {
            chosen(&pair, &mut peer, &request).await
        };
        let wait = if road == "no frame left" {
            Duration::ZERO
        } else {
            WAIT
        };
        let ask = placement.decode_asked(&host.objects, &request, wait);
        let picked = [(pair.rows(0).0, pair.rows(1).1)];
        let told = match road {
            "a decode taken" | "out of turn with a pick" => {
                Some(pairs_under(&picked, &[proto::Side::Decode]))
            }
            "the controller's refusal" => Some(busy()),
            "a decision that placed nobody" => Some(queue()),
            _ => None,
        };
        let asked = match told {
            Some(told) => host.answered(&mut peer, ask, told, None).await.1,
            None => timeout(PATIENCE, ask).await.expect("the ask ends"),
        };
        if road == "out of turn with a pick" {
            placement.sent(Side::Decode);
        }
        let said = placement.decode_placed_saying(asked, &request);
        assert_eq!(said, (answer, None), "{road}");
        assert_eq!(placement.decode_chosen(), chosen_behind, "{road}");
        if road == "out of turn with a pick" {
            let given_back = released_decode(Reason::CommitFailed);
            assert_eq!(report(&mut peer).await, given_back, "{road}");
        }
    }
}

/// The sides of a pair placed behind a later decode keep the order of its
/// words over a link, for a host that keeps no whole placement. A prefill's
/// end said ahead of the decode's send waits for that send: the decode is
/// booked at it, and the prefill's end follows it.
#[tokio::test(start_paused = true)]
async fn the_sides_of_a_later_decode_hold_the_prefills_end_for_the_decodes_send() {
    let mut peer = Peer::speaking(1, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer);
    let (host, request) = (&pair.host, again(&pair));
    let told = pairs_under(&[pair.rows(1)], &[proto::Side::Prefill]);
    let (_, asked) = host.asked_beside(&mut peer, &request, told, None).await;
    let placement = asked.place(&request).expect("a placement");
    let (mut prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    prefill.sent();
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the prefill's send");
    };
    assert_eq!(sent.side, i32::from(proto::Side::Prefill));
    prefill
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(prefill);
    assert!(
        silent(&mut peer),
        "the prefill's end waits for the decode's send"
    );
    decode.sent();
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's send");
    };
    assert_eq!(sent.side, i32::from(proto::Side::Decode));
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end, behind the decode's send");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));
    decode
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(decode);
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the decode's end");
    };
    assert_eq!(end.side, i32::from(proto::Side::Decode));
    assert!(silent(&mut peer));
}

/// A decode side its call gave up keeps the order of its pair, and holds
/// its prefill's end no longer than a chosen decode does. A prefill's end
/// said ahead of the decode's send waits for that send, which says nothing
/// of the decode. One said behind that send is said when it comes, behind
/// a call that took no decode and behind an answer dropped unplaced.
#[tokio::test(start_paused = true)]
async fn a_side_its_call_gave_up_holds_its_prefills_end_to_its_send_alone() {
    for sent_first in [false, true] {
        let mut peer = Peer::speaking(2, 2);
        peer.read_hello().await;
        let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
        let (host, request) = (&pair.host, again(&pair));
        let placement = chosen(&pair, &mut peer, &request).await;
        let (prefill, decode) = placement.kept().sides();
        let mut decode = decode.expect("a pair's decode side");
        let ask = decode.decode_asked(&host.objects, &request, WAIT);
        let late = timeout(PATIENCE, ask).await.expect("the wait ends the ask");
        let untaken = Some(Unplaced::NoWorkers);
        assert_eq!(decode.decode_placed(late, &request).err(), untaken);
        assert!(!decode.decode_chosen(), "the side is given up");
        if sent_first {
            decode.sent();
            assert!(silent(&mut peer), "a side given up says nothing");
        }
        let ended = Outcome::reported(200, TransportClass::Ok);
        prefill.side_end().reported(ended);
        drop(prefill);
        if !sent_first {
            assert!(silent(&mut peer), "the prefill's end waits for the send");
            decode.sent();
        }
        let Frame::Completed(end) = report(&mut peer).await else {
            panic!("the prefill's end: {sent_first}");
        };
        assert_eq!(end.side, i32::from(proto::Side::Prefill));
        assert!(silent(&mut peer), "a side given up says nothing");
    }

    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 2, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    let placement = chosen(&pair, &mut peer, &request).await;
    let (prefill, decode) = placement.kept().sides();
    let mut decode = decode.expect("a pair's decode side");
    let ask = decode.decode_asked(&host.objects, &request, WAIT);
    let told = pairs_under(&[pair.rows(0)], &[proto::Side::Decode]);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    drop(asked);
    assert_eq!(report(&mut peer).await, released_decode(Reason::Abandoned));
    decode.sent();
    assert!(silent(&mut peer), "a side given up says nothing");
    prefill
        .side_end()
        .reported(Outcome::reported(200, TransportClass::Ok));
    drop(prefill);
    let Frame::Completed(end) = report(&mut peer).await else {
        panic!("the prefill's end, behind an answer dropped and a send");
    };
    assert_eq!(end.side, i32::from(proto::Side::Prefill));
    assert!(silent(&mut peer));
}

/// The length in microseconds of the veto of the breaker's kind the link
/// says next, under the record `row`: no other frame comes ahead of it.
async fn veto_said(peer: &mut Peer, row: WorkerId) -> u32 {
    let Frame::Veto(said) = report(peer).await else {
        panic!("a veto comes first");
    };
    let breaker = proto::gateway_veto::Kind::Breaker;
    let stated = (said.worker_id, said.kind(), said.clear);
    assert_eq!(stated, (row.0, breaker, false));
    said.for_micros
}

/// What is left of a breaker's open window of 30 seconds, read within a
/// second of its opening, in the microseconds a veto of it states.
const WINDOW_LEFT: std::ops::RangeInclusive<u32> = 29_000_001..=30_000_000;

/// A target passed over for the host's own circuit breaker says the host's
/// veto of its worker, where the host turned the saying on. A link that
/// was not told says nothing. Told, it says one frame of the breaker's
/// kind under the target's record, for what is left of the breaker's open
/// window, ahead of the dispatch of the target taken. Each later answer
/// that names the worker inside that window is passed over with nothing
/// said: one frame a window.
#[tokio::test(start_paused = true)]
async fn a_target_its_breaker_refuses_says_the_hosts_veto_once_a_window() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    trip(&host.workers[0]);
    for (turn, id) in ["\u{1}", "\u{2}", "\u{3}", "\u{4}"].into_iter().enumerate() {
        // The first answer finds a link that was not told.
        if turn == 1 {
            host.link.say_breaker_vetoes();
        }
        let stated = || PlaceRequest {
            request_id: Some(id),
            ..host.request()
        };
        let told = pick_of(&[host.rows[0], host.rows[1]]);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if turn == 1 {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: turn {turn}");
        };
        assert_eq!(sent.target_index, 1);
        placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
        let Frame::Completed(_) = report(&mut peer).await else {
            panic!("the end");
        };
    }
    assert!(silent(&mut peer));
}

/// A target passed over for another cause says no veto: one that is not
/// ready by its status and one whose object left the list, each with its
/// breaker open, and one the route's rule refuses.
#[tokio::test(start_paused = true)]
async fn a_target_passed_over_for_another_cause_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(4, &peer);
    host.link.say_breaker_vetoes();
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;

    // The first worker turned not ready with its breaker open, and the
    // second left the list with its breaker open.
    trip(&host.workers[0]);
    host.workers[0].set_status(WorkerStatus::NotReady);
    trip(&host.workers[1]);
    let stay = [0, 2, 3].map(|at| Arc::clone(&host.workers[at]));
    let now = PublishedList::new(stay.into_iter().collect());
    let admits = |worker: &dyn Worker| worker.url() != host.workers[2].url();
    let again = PlaceRequest {
        request_id: Some(ID),
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(now.lent()))
    };
    let mut placement = asked.place(&again).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[3]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto ahead of it");
    };
    assert_eq!(sent.target_index, 3);
}

/// A pair's side says the host's veto as a single request's worker does:
/// a prefill its own breaker refuses, then the decode of the next target.
/// Each is one frame under its own record, and the third target is taken.
#[tokio::test(start_paused = true)]
async fn a_pairs_side_its_breaker_refuses_says_the_hosts_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::new(3, &peer);
    pair.host.link.say_breaker_vetoes();
    let stated = || PairHost::request(ID, pair.lists(&Open));
    trip(pair.workers(0).0);
    trip(pair.workers(1).1);
    let told = pairs_of(&[pair.rows(0), pair.rows(1), pair.rows(2)]);
    let (_, asked) = pair.host.asked(&mut peer, &stated(), told).await;
    let mut placement = asked.place(&stated()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, pair.workers(2).0));
    for row in [pair.rows(0).0, pair.rows(1).1] {
        let left = veto_said(&mut peer, row).await;
        assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    }
    placement.sent(Side::Prefill);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the prefill's dispatch, and no third veto");
    };
    assert_eq!(sent.target_index, 2);
}

/// A decode call's decode says the host's veto too: one its own breaker
/// refuses is passed over with one frame under its record, ahead of the
/// dispatch of the decode taken.
#[tokio::test(start_paused = true)]
async fn a_decode_calls_decode_its_breaker_refuses_says_the_hosts_veto() {
    let mut peer = Peer::speaking(2, 2);
    peer.read_hello().await;
    let pair = PairHost::of(later(), 3, 0, &peer).paired_with_all();
    let (host, request) = (&pair.host, again(&pair));
    host.link.say_breaker_vetoes();
    let mut placement = chosen(&pair, &mut peer, &request).await;
    let ask = placement.decode_asked(&host.objects, &request, WAIT);
    let (prefill, refused, taken) = (pair.rows(0).0, pair.rows(2).1, pair.rows(1).1);
    let picked = [(prefill, refused), (prefill, taken)];
    let told = pairs_under(&picked, &[proto::Side::Decode]);
    trip(pair.workers(2).1);
    let (_, asked) = host.answered(&mut peer, ask, told, None).await;
    placement.decode_placed(asked, &request).expect("a decode");
    let left = veto_said(&mut peer, refused).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    placement.sent(Side::Decode);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the decode's dispatch, and no second veto");
    };
    assert_eq!(sent.target_index, 1);
}

/// An encoder its own breaker refuses says the host's veto too, under its
/// own record. Behind it no target is taken: the veto is said ahead of the
/// release that gives the answer up.
#[tokio::test(start_paused = true)]
async fn an_encoder_its_breaker_refuses_says_the_hosts_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let pair = PairHost::with_encoders(2, 2, &peer);
    let host = &pair.host;
    host.link.say_breaker_vetoes();
    let encoders = pair.encoders.lent();
    let three = EncodeLists::of(pair.lists(&Open), encoders, &[HANDS; 2], &[1, 1]);
    let keys = [Identity::NONE; 2];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let stated = PlaceRequest {
        request_id: Some(ID),
        encode: Some(items),
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three))
    };
    let (held, refused) = (pair.encoder(0).0, pair.encoder(1).0);
    trip(pair.encoder(1).1);
    let beside = Some(placed_on(&[held, refused], false));
    let told = pairs_of(&[pair.rows(1)]);
    let (_, asked) = host.asked_beside(&mut peer, &stated, told, beside).await;
    let _own = asked.place(&stated);
    let left = veto_said(&mut peer, refused).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let given_up = released_whole(Reason::CommitFailed);
    assert_eq!(report(&mut peer).await, given_up);
}

/// The release of the answer's lease that follows a placement of the
/// host's own engine, or its refusal, behind an answer none of whose
/// targets held: no veto was said ahead of it.
async fn given_up_with_no_veto(peer: &mut Peer) {
    assert_eq!(report(peer).await, released(Reason::CommitFailed));
}

/// A worker its breaker refuses says no veto where no other worker of its
/// list is ready by its status. The controller would be left nothing to
/// answer, and its shed would be the request's answer. So the target is
/// passed over with nothing said, and the host's own engine is asked, as
/// with no veto: it finds no worker either.
#[tokio::test(start_paused = true)]
async fn a_worker_left_alone_by_the_others_status_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    for other in &host.workers[1..] {
        other.set_status(WorkerStatus::NotReady);
    }
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let own = asked.place(&host.request());
    assert!(own.is_err(), "no worker of the list can be sent to");
    given_up_with_no_veto(&mut peer).await;
    assert!(silent(&mut peer));
}

/// A worker its breaker refuses says no veto where the one other worker
/// of its list bears this link's veto already. The first worker's veto is
/// said: the second stands. Then the second worker's breaker opens inside
/// that window, and the first one's lets requests through again. The
/// second is passed over with nothing said, and the answer's next target
/// takes the request: the first worker, which the controller of this case
/// still names.
#[tokio::test(start_paused = true)]
async fn a_worker_left_alone_by_the_links_own_veto_says_no_veto() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    let first = || PlaceRequest {
        request_id: Some("\u{1}"),
        ..host.request()
    };
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &first(), told).await;
    let mut placement = asked.place(&first()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    placement.sent(Side::Single);
    let left = veto_said(&mut peer, host.rows[0]).await;
    assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
    let Frame::Dispatched(_) = report(&mut peer).await else {
        panic!("the dispatch");
    };

    host.workers[0].reset_circuit_breaker();
    trip(&host.workers[1]);
    let second = || PlaceRequest {
        request_id: Some("\u{2}"),
        ..host.request()
    };
    let told = pick_of(&[host.rows[1], host.rows[0]]);
    let (_, asked) = host.asked(&mut peer, &second(), told).await;
    let mut placement = asked.place(&second()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[0]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto ahead of it");
    };
    assert_eq!(sent.target_index, 1);
    assert!(silent(&mut peer));
}

/// A second model the first worker of a case's host names beside
/// [`MODEL`]: no other worker of the host serves it.
const SECOND_MODEL: &str = "second-model";

/// A worker of two models says no veto where it stands alone in one of
/// them. Its request's own list holds another worker, and the holder's
/// registry lists it alone under its second model: a veto would leave the
/// controller nothing to answer a request of that model. A worker of two
/// models that stands beside another in both says its veto.
#[tokio::test(start_paused = true)]
async fn a_worker_of_two_models_alone_in_one_says_no_veto() {
    for (beside, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        // The first worker names both models, and so does the second
        // where the case stands it beside the first.
        let models = |at: usize| {
            let mut named = vec![MODEL.to_owned()];
            if at == 0 || (at == 1 && beside) {
                named.push(SECOND_MODEL.to_owned());
            }
            named
        };
        let host = Host::serving(preset("round_robin"), 3, &peer, models);
        let alone = host.objects.registry().get_by_model(SECOND_MODEL);
        assert_eq!(alone.len(), if beside { 2 } else { 1 });
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if beside {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: beside {beside}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// A worker its breaker refuses says no veto where the one other worker
/// of its list bears the host's own veto of the other kind. A worker is
/// vetoed for the gateway while one kind stands, so the controller holds
/// that worker back too, and a breaker's veto beside it would leave the
/// host none. Nothing is said, and the answer's next target takes the
/// request: the case's controller still names it.
#[tokio::test(start_paused = true)]
async fn a_worker_left_alone_by_the_hosts_veto_of_another_kind_says_no_veto() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    host.link.say_breaker_vetoes();
    let liveness = proto::gateway_veto::Kind::Liveness;
    let minute = Duration::from_secs(60);
    host.link
        .veto(host.rows[1], liveness, minute)
        .expect("the host's own veto");
    let Frame::Veto(own) = report(&mut peer).await else {
        panic!("the host's own veto comes first");
    };
    assert_eq!((own.worker_id, own.kind()), (host.rows[1].0, liveness));
    trip(&host.workers[0]);
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto of the breaker's kind ahead of it");
    };
    assert_eq!(sent.target_index, 1);
    assert!(silent(&mut peer));
}

/// A worker its breaker refuses says its veto only beside a worker this
/// host dials. The host follows every row of its models, another
/// gateway's host-local worker among them, and holds that worker's object
/// ready by its status. The controller answers this host no such worker,
/// so a veto beside it alone would leave the host none: nothing is said.
/// Beside a host-local worker of this host's own the veto is said. The
/// case's answer names both workers, to show what is said behind the
/// first: a controller names the second to the gateway that dials it.
#[tokio::test(start_paused = true)]
async fn a_worker_beside_one_another_gateway_alone_dials_says_no_veto() {
    for (own, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let here = peer.link.gateway().expect("the welcome echoes a subject");
        let dials = if own { here } else { GatewayId(here.0 ^ 1) };
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, Reachability::Gateway(dials)),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if own {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: own {own}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// A redial under another name that fails leaves the guard the key of
/// the session that stands. The host is in session under one name, and
/// its redial under another reaches a listener that answers nothing. The
/// one worker beside the refused one is a host-local worker of that other
/// name. The controller answers this host no such worker, so a veto
/// beside it alone would leave the host none: nothing is said.
#[tokio::test(start_paused = true)]
async fn a_redial_that_fails_under_another_name_says_no_veto_beside_one_that_name_dials() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let here = peer.link.gateway().expect("the welcome echoes a subject");
    let other = "another-gateway";
    let dials = gateway_id(other);
    assert_ne!(dials, here, "two names, two keys");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a listener that answers nothing");
    let address = listener.local_addr().expect("the listener's address");
    let endpoint = tonic::transport::Endpoint::from_shared(format!("http://{address}"));
    let dialed = peer.link.redial(endpoint.expect("a URI"), other).await;
    assert!(matches!(dialed, Err(Error::NoAnswer { .. })), "{dialed:?}");
    assert!(peer.link.stands(), "a dial that failed lets no session go");
    assert_eq!(
        peer.link.gateway(),
        Some(here),
        "the standing session's key"
    );
    let reach = |at: usize| match at {
        1 => (WireModes::HTTP, Reachability::Gateway(dials)),
        _ => (WireModes::HTTP, Reachability::Any),
    };
    let models = |_| vec![MODEL.to_owned()];
    let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
    host.link.say_breaker_vetoes();
    trip(&host.workers[0]);
    let told = pick_of(&host.rows);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("the dispatch, and no veto ahead of it");
    };
    assert_eq!(sent.target_index, 1);
    assert!(silent(&mut peer));
}

/// A redial that is welcomed under another name moves the key the guard
/// reads: the welcome that stands echoes the other subject. Beside a
/// host-local worker of the first name nothing is said, and beside one of
/// the name the session stands under the veto is said.
#[tokio::test(start_paused = true)]
async fn a_redial_welcomed_under_another_name_says_its_veto_beside_one_that_name_dials() {
    let other = "another-gateway";
    for (theirs, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let first = peer.link.gateway().expect("the first session's subject");
        drop(peer.redial_as(1, Some(other)));
        peer.read_hello().await;
        let here = peer.link.gateway().expect("the next session's subject");
        assert_eq!(here, gateway_id(other));
        assert_ne!(here, first, "two names, two keys");
        let dials = if theirs { here } else { first };
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, Reachability::Gateway(dials)),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if theirs {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: theirs {theirs}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// An answer placed while the link's next session waits for its welcome
/// says no veto. The host is in session under one name when its answer
/// comes, and the worker beside the refused one is a host-local worker of
/// that name: placed under that session, the answer says the veto. Placed
/// while the link is dialed again, it says nothing. The next session is
/// seated, and the welcome that names its gateway has not come: it can
/// name one that does not dial that worker. That session sends its hello
/// alone, and the link bears no veto.
#[tokio::test(start_paused = true)]
async fn an_answer_placed_ahead_of_the_next_welcome_says_no_veto() {
    for (redialed, turn) in [(false, "\u{1}"), (true, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let here = peer.link.gateway().expect("the welcome echoes a subject");
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, Reachability::Gateway(here)),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        if !redialed {
            let mut placement = asked.place(&stated()).expect("a placement");
            assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
            placement.sent(Side::Single);
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
            continue;
        }
        let place = || asked.place(&stated());
        let (placed, sent) = Peer::ahead_of_a_welcome(&host.link, place);
        let placement = placed.expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        let [hello] = sent.as_slice() else {
            panic!("the hello alone: {sent:?}");
        };
        assert!(matches!(hello.frame, Some(Frame::Hello(_))));
        assert!(!host.link.vetoed(host.rows[0]), "the link bears no veto");
    }
}

/// A link whose welcome echoes no subject is no gateway the guard can
/// name. Beside a host-local worker nothing is said, whichever gateway
/// its row names: the guard leans on no row that names a gateway. Beside
/// a worker every gateway reaches the veto is said, as under a welcome
/// that echoes a subject.
#[tokio::test(start_paused = true)]
async fn a_welcome_that_echoes_no_subject_says_no_veto_beside_one_a_gateway_alone_dials() {
    for (named, turn) in [(true, "\u{1}"), (false, "\u{2}")] {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let first = peer.link.gateway().expect("the first session's subject");
        drop(peer.redial_as(1, None));
        peer.read_hello().await;
        assert_eq!(peer.link.gateway(), None, "the welcome echoes no subject");
        let from = if named {
            Reachability::Gateway(first)
        } else {
            Reachability::Any
        };
        let reach = |at: usize| match at {
            1 => (WireModes::HTTP, from),
            _ => (WireModes::HTTP, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if !named {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: named {named}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// A worker its breaker refuses says its veto only beside a worker that
/// states every wire it states. A frame that states one wire takes the
/// workers that state it. So beside a worker of fewer wires a veto would
/// leave the frames of the missing wire no worker: nothing is said.
/// Beside a worker of the same wires, or of more, the veto is said. A
/// worker that states no wire is taken by the frames that state none,
/// which take whomever the host dials: its veto is said beside any
/// worker the host dials, one of no wire among them.
#[tokio::test(start_paused = true)]
async fn a_worker_beside_one_of_fewer_wires_says_no_veto() {
    let both = WireModes::HTTP.union(WireModes::GRPC);
    let all = both.union(WireModes::ZMQ);
    let none = WireModes::NONE;
    let turns = [
        (both, WireModes::HTTP, false, "\u{1}"),
        (both, both, true, "\u{2}"),
        (both, all, true, "\u{3}"),
        (none, WireModes::HTTP, true, "\u{4}"),
        (none, none, true, "\u{5}"),
    ];
    for (refused, beside, said, turn) in turns {
        let mut peer = Peer::new(1);
        peer.read_hello().await;
        let reach = |at: usize| match at {
            0 => (refused, Reachability::Any),
            _ => (beside, Reachability::Any),
        };
        let models = |_| vec![MODEL.to_owned()];
        let host = Host::reached(preset("round_robin"), 2, &peer, models, reach);
        host.link.say_breaker_vetoes();
        trip(&host.workers[0]);
        let stated = || PlaceRequest {
            request_id: Some(turn),
            ..host.request()
        };
        let told = pick_of(&host.rows);
        let (_, asked) = host.asked(&mut peer, &stated(), told).await;
        let mut placement = asked.place(&stated()).expect("a placement");
        assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
        placement.sent(Side::Single);
        if said {
            let left = veto_said(&mut peer, host.rows[0]).await;
            assert!(WINDOW_LEFT.contains(&left), "the window's rest: {left}");
        }
        let Frame::Dispatched(sent) = report(&mut peer).await else {
            panic!("the dispatch, and no veto ahead of it: {refused:?} beside {beside:?}");
        };
        assert_eq!(sent.target_index, 1);
        assert!(silent(&mut peer));
    }
}

/// The number a controller tells of a row whose runtime nobody reads,
/// over gRPC and over HTTP.
const TOLD: u32 = 16_777_218;
const TOLD_OTHER: u32 = 16_777_217;

/// A host of three rows and its list of them, for a request held to one
/// runtime. `rows` states three numbers of each worker, zero for none: the
/// one its controller told of the row, the runtime the row's registration
/// stated, and the host's own number of the worker's runtime, which its
/// list states.
fn held_host(peer: &Peer, rows: [(u32, u32, u32); 3]) -> (Host, PublishedList) {
    let host = Host::stating(preset("round_robin"), 3, peer, |at, facts| {
        (facts.wire_number, facts.demand_facts.runtime) = (rows[at].0, rows[at].1);
    });
    let list = numbered(&host.workers, &rows.map(|(_, _, own)| own));
    (host, list)
}

/// `workers` as a host lists them with its own number of each one's
/// runtime, `own`.
fn numbered(workers: &Arc<[Arc<dyn Worker>]>, own: &[u32]) -> PublishedList {
    let mut own = own.iter();
    PublishedList::with_facts(Arc::clone(workers), |_| {
        let mut facts = FixedFacts::default();
        facts.demands.runtime = *own.next().expect("a number a worker");
        facts
    })
}

/// A single request over `list` held to the runtime `held`, a number of
/// its host's own.
fn held_to(list: &PublishedList, held: u32) -> PlaceRequest<'_> {
    PlaceRequest {
        request_id: Some(ID),
        demands: Demands {
            runtime: held,
            ..Demands::default()
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
    }
}

/// The runtime a frame demands, zero where it demands none.
fn demanded(sent: proto::DecideRequest) -> u32 {
    sent.demands.map_or(0, |demands| demands.runtime)
}

/// A single request held to one runtime is asked by the number its
/// controller reads the held workers' rows by: the number the controller
/// told of a row whose registration stated no runtime, and the number the
/// registration stated otherwise. The host's own number of a runtime
/// crosses in no such frame. A request over a list that states no facts is
/// asked as stated: its host states nothing of its workers.
#[tokio::test(start_paused = true)]
async fn a_held_request_is_asked_by_the_number_its_controller_reads_the_held_rows_by() {
    let mut peer = Peer::speaking(9, 3);
    peer.read_hello().await;
    // Two workers of one wire and one of another, which the host numbers 5,
    // 5 and 9. Its controller told a number of its own of each.
    let rows = [(TOLD, 0, 5), (TOLD, 0, 5), (TOLD_OTHER, 0, 9)];
    let (host, list) = held_host(&peer, rows);
    // No frame here is answered, and an id whose answer is due is asked
    // no second time: each ask states an id of its own.
    let framed = |host: &Host, peer: &mut Peer, list: &PublishedList, held: u32, id| {
        let request = PlaceRequest {
            request_id: Some(id),
            ..held_to(list, held)
        };
        demanded(host.frame(peer, &request))
    };
    assert_eq!(framed(&host, &mut peer, &list, 5, "a"), TOLD);
    assert_eq!(framed(&host, &mut peer, &list, 9, "b"), TOLD_OTHER);
    let bare = PublishedList::new(Arc::clone(&host.workers));
    assert_eq!(framed(&host, &mut peer, &bare, 5, "d"), 5);
    assert_eq!(framed(&host, &mut peer, &list, 0, "e"), 0);

    // A party that numbers both: each row's registration stated the number
    // the host states of the worker, and the frame states that number.
    let rows = [(TOLD, 7, 7), (TOLD, 7, 7), (TOLD_OTHER, 8, 8)];
    let (host, list) = held_host(&peer, rows);
    assert_eq!(framed(&host, &mut peer, &list, 7, "f"), 7);
    // A registration's number that names the held workers alone is the
    // frame's, whatever the host numbers them.
    let rows = [(TOLD, 7, 5), (TOLD, 7, 5), (TOLD_OTHER, 8, 9)];
    let (host, list) = held_host(&peer, rows);
    assert_eq!(framed(&host, &mut peer, &list, 5, "g"), 7);
}

/// Nothing is asked for a request held to one runtime where its controller
/// reads the held workers' rows by no one number that names them alone.
/// There are four such cases: a held worker the holder keeps no row for; a
/// held row that states no runtime and was told no number; two held rows
/// read by two numbers; and a number a registration stated that a worker
/// off the hold is read by too. No frame leaves, the call states no cause,
/// and the host's own engine places the request on a held worker.
///
/// Nothing is asked either where the list states facts and no worker of it
/// states the request's number: an answer names a worker of the list, and
/// the host holds the request to none of them. The host's own engine then
/// places nothing.
#[tokio::test(start_paused = true)]
async fn a_held_request_its_controller_reads_by_no_one_number_is_not_asked() {
    let mut peer = Peer::speaking(2, 3);
    peer.read_hello().await;
    let cases = [
        ("no number", [(0, 0, 5), (TOLD, 0, 5), (TOLD_OTHER, 0, 9)]),
        (
            "two numbers",
            [(TOLD, 0, 5), (TOLD_OTHER, 0, 5), (TOLD, 0, 9)],
        ),
        (
            "off the hold",
            [(TOLD, 7, 5), (TOLD, 7, 5), (TOLD_OTHER, 7, 9)],
        ),
    ];
    for (case, rows) in cases {
        let (host, list) = held_host(&peer, rows);
        let request = held_to(&list, 5);
        let asked = host.ask(&request).await;
        assert!(asked.unavailable().is_none(), "{case}: no cause");
        assert!(poll(pin!(peer.requests.next())).is_pending(), "{case}");
        let placement = asked.place(&request).expect("the host's own placement");
        let held = host.workers[..2].iter();
        let on_held = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        assert!(held.clone().any(on_held), "{case}: on a held worker");
        assert_eq!(placement.profile, "round_robin", "{case}");
    }

    // A held worker the holder keeps no row for: another writer's object.
    let rows = [(TOLD, 0, 5), (TOLD, 0, 5), (TOLD_OTHER, 0, 9)];
    let (host, _) = held_host(&peer, rows);
    let stray = ready_worker("http://stray-0:8000", MODEL);
    let with_stray: Arc<[Arc<dyn Worker>]> = host.workers.iter().cloned().chain([stray]).collect();
    let list = numbered(&with_stray, &[5, 5, 9, 5]);
    let request = held_to(&list, 5);
    let asked = host.ask(&request).await;
    assert!(asked.unavailable().is_none(), "no row: no cause");
    assert!(poll(pin!(peer.requests.next())).is_pending(), "no row");
    drop(asked);

    // A number no worker of the list states: the host holds the request to
    // nobody an answer could name.
    let rows = [(TOLD, 0, 5), (TOLD, 0, 5), (TOLD_OTHER, 0, 9)];
    let (host, list) = held_host(&peer, rows);
    let request = held_to(&list, 4);
    let asked = host.ask(&request).await;
    assert!(asked.unavailable().is_none(), "nobody held: no cause");
    assert!(poll(pin!(peer.requests.next())).is_pending(), "nobody held");
    assert!(asked.place(&request).is_err(), "nobody held: no placement");
}

/// A target of an answer to a request held to one runtime holds only on a
/// worker the host states that runtime of: one off the hold is passed over
/// for the next, and the dispatch names the target taken. An answer whose
/// every target is off the hold is given up, and the host's own engine
/// places the request on a held worker.
///
/// No target passes either where the list the answer is placed over
/// states the request's number of no worker: the answer is given up
/// whoever it names, and the host's own engine places nothing.
#[tokio::test(start_paused = true)]
async fn an_answers_target_off_the_requests_hold_is_passed_over() {
    let mut peer = Peer::speaking(3, 3);
    peer.read_hello().await;
    let rows = [(TOLD_OTHER, 0, 9), (TOLD, 0, 5), (TOLD, 0, 5)];
    let (host, list) = held_host(&peer, rows);
    let request = held_to(&list, 5);
    let told = pick_of(&[host.rows[0], host.rows[2]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let mut placement = asked.place(&request).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[2]));
    placement.sent(Side::Single);
    let Frame::Dispatched(sent) = report(&mut peer).await else {
        panic!("a dispatch");
    };
    assert_eq!((sent.lease_id, sent.target_index), (LEASE, 1));
    placement.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    assert!(matches!(report(&mut peer).await, Frame::Completed(_)));

    let told = pick_of(&[host.rows[0]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let (placed, gave_up) = asked.place_saying(&request);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let placement = placed.expect("the host's own placement");
    let held = host.workers[1..].iter();
    let on_held = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
    assert!(held.clone().any(on_held), "on a held worker");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));

    // The answer names the two held workers, and the list it is placed
    // over states the number of nobody.
    let told = pick_of(&[host.rows[1], host.rows[2]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let moved = numbered(&host.workers, &[9, 9, 9]);
    let (placed, gave_up) = asked.place_saying(&held_to(&moved, 5));
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert!(placed.is_err(), "nobody held: no placement");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
}
