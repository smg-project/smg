//! The cases of a host's one call for a request under a controller
//! ([`InProcess::place_asked`], then [`Asked::place`]): a single request,
//! a pair and an encode request asked over the host's link, and placed on
//! the host's own worker objects. Each case states its request once for
//! each half, as a host does.

mod held;

use std::{future::Future, num::NonZeroU16, pin::pin, sync::mpsc, task::Poll, thread};

use smg_worker::{identity::basic::WorkerLoadGuard, registry::WorkerRegistry};
use tokio::time::timeout;
use tokio_stream::StreamExt as _;

use super::*;
use crate::{
    engine::{
        decision_engine::{DecisionRefused, DecodeRefused, TokenKey},
        in_process::lists::WALKED,
        view::WireModes,
        EncoderFacts, IssuedSession, Refusal,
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
    store::{
        identity, EncodeHandoff, GatewayId, MemoryStore, Reachability, Registrant, WorkerFacts,
    },
    tracking::{lease::TransportClass, Placed, PlacedPair, PlacementSide, Stated},
    worker_host::{Members, Objects},
};

mod decode_calls;
mod encodes;
mod ends;
mod frames;
mod held_lists;
mod pairs;
mod profiles;
mod put_out;
mod vetoes;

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
        would_refuse: 0,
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

/// A target of a next life's row is not placed on the old life's object.
/// The lay of a key's next life writes the row's entry ahead of the
/// registry's write. Between the two the registry lists the old life's
/// object under the entry's id, and a list lent there holds that object,
/// ready. The holder counts such a write, and the registry is asked
/// nothing inside it: the target is passed over, and the host's own engine
/// decides the request. Here the next life is another worker, whose wire
/// moved. The case holds the old object's lock, so the lay stands ahead of
/// the registry's write.
#[tokio::test(start_paused = true)]
async fn a_target_of_a_next_lifes_row_is_not_placed_on_the_old_lifes_object() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let key = "http://worker-0:8000".to_owned();
    let next_row = identity(&key, 2);
    let told = pick_of(&[next_row]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;

    let (objects, store) = (&host.objects, &host.store);
    let registry = objects.registry();
    let id = objects.object(host.rows[0]).expect("the row's object");
    let stood = registry.get(&id).expect("it stands").revision();
    let another = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 2,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        reachable_from: Reachability::Any,
        ..WorkerFacts::default()
    };
    let (holds, held) = mpsc::channel();
    let (lets_go, let_go) = mpsc::channel();
    let (places, placed) = mpsc::channel();
    let ((placed, gave_up), late) = thread::scope(|scope| {
        let hold = scope.spawn(move || {
            registry.apply_if_revision(&id, stood, |_| {
                holds.send(()).expect("the case waits on the hold");
                let_go.recv().expect("the case lets the hold go");
                ((), None)
            })
        });
        held.recv().expect("the old object's lock is held");
        let lay = scope.spawn(move || objects.upsert(store, another, Registrant::Control));
        // The hold is let go behind the placing, or behind the case's
        // patience where the placing waits on the lay: the case then fails.
        let end = scope.spawn(move || {
            let late = placed.recv_timeout(PATIENCE).is_err();
            lets_go.send(()).expect("the hold waits");
            late
        });
        let deadline = Instant::now() + PATIENCE;
        while objects.object(next_row).is_none() {
            assert!(Instant::now() < deadline, "the lay wrote no entry");
            thread::yield_now();
        }
        let answer = asked.place_saying(&host.request());
        // The end that ran out of patience took its receiver with it.
        places.send(()).ok();
        let late = end.join().expect("the end returned");
        assert!(hold.join().expect("the hold ended").is_some());
        assert!(lay.join().expect("the lay ended").is_some(), "a next life");
        (answer, late)
    });
    assert!(!late, "the placing waited on the lay");
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    let placement = placed.expect("the host's own placement");
    assert!(host.decided_itself(&placement));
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

/// A host's engine whose document places a pair, each side by turns.
fn paired() -> InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    engine_of(&document)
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

/// A controller's refusal under a limit names its amount to the request's
/// host. The asked call writes the amount that the shed states in the cell
/// the request lends ([`PlaceRequest::refusal_amount`]), as the engine's
/// own limits do. A limit's shed that states none, as a controller older
/// than the field sends it, writes none over what the cell held. A shed
/// under another name writes nothing there.
#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_under_a_limit_names_its_amount() {
    use crate::engine::LimitAmount;

    // A window for the case's four asks.
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(2, &peer);
    let lacking = Cell::new(None);
    let mut request = host.request();
    request.refusal_amount_kept = Some(&lacking);
    for (name, sent, read) in [
        (
            ADMISSION_LIMIT,
            proto::LimitAmount::Tokens,
            Some(LimitAmount::Tokens),
        ),
        // Another name's shed leaves the cell as the limit's shed wrote it.
        (
            "capacity",
            proto::LimitAmount::Requests,
            Some(LimitAmount::Tokens),
        ),
        (
            ADMISSION_LIMIT,
            proto::LimitAmount::Requests,
            Some(LimitAmount::Requests),
        ),
        (ADMISSION_LIMIT, proto::LimitAmount::Unspecified, None),
    ] {
        let shed = proto::Shed {
            reason: proto::ShedReason::FlowLimit.into(),
            emptied_by: name.to_owned(),
            retry_after_secs: 7,
            amount: sent.into(),
            ..proto::Shed::default()
        };
        let told = Answer::Decision(proto::Decision {
            outcome: Some(Told::Shed(shed)),
            ..proto::Decision::default()
        });
        let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
        assert!(asked.place(&request).is_err(), "a shed");
        assert_eq!(request.refusal_amount(), read, "{name}: {sent:?}");
    }
    assert_eq!(host.request().refusal_amount(), None, "no cell is lent");
    assert!(silent(&mut peer), "a refusal holds no lease");
}

/// A controller's refusal carries no block: its host answers by the block
/// of its own document, which the asked call names in the cell that the
/// request lends ([`PlaceRequest::refusal_block`]). A limit's shed reads
/// the block of the host's limit that states the amount the shed names,
/// and the place's own answer where that limit writes none. A limit's
/// shed that names no amount, as a controller older than the field sends
/// it, reads the place's own where the host's limits answer apart. A shed
/// under the hold's name reads the scheduler's own answer, and a shed
/// under any other name reads no block.
#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_reads_its_block_off_the_hosts_own_document() {
    use crate::{
        document::spec::AppliedSpec,
        engine::{decision::ADMISSION, RefusalBlock},
        stages::registry::StageRegistry,
    };

    // The host's own document: its binding names an admission of two
    // limits in `enforce`, the tokens' under a written block.
    let written = serde_json::json!({ "status": 529, "headers": { "x-busy": "tokens" } });
    let admission = serde_json::json!({ "rate_limits": [
        { "by": "admission", "tokens_per_minute": 1000, "mode": "enforce", "refusal": written },
        { "by": "admission", "requests_per_minute": 1000, "mode": "enforce" },
    ]});
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let admission = serde_json::from_value(admission).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));

    // A window for the case's five asks.
    let mut peer = Peer::new(5);
    peer.read_hello().await;
    let host = Host::of(engine, 2, &peer);
    // A block's status, and how many headers it adds.
    let answer = |block: Option<RefusalBlock>| {
        block.map(|block| (block.status().as_u16(), block.headers().len()))
    };
    for (name, sent, read) in [
        (ADMISSION_LIMIT, proto::LimitAmount::Tokens, Some((529, 1))),
        (
            ADMISSION_LIMIT,
            proto::LimitAmount::Requests,
            Some((429, 0)),
        ),
        (
            ADMISSION_LIMIT,
            proto::LimitAmount::Unspecified,
            Some((429, 0)),
        ),
        (ADMISSION, proto::LimitAmount::Unspecified, Some((503, 0))),
        ("capacity", proto::LimitAmount::Unspecified, None),
    ] {
        // Each ask lends a cell that holds none.
        let kept: Cell<Option<RefusalBlock>> = Cell::new(None);
        let mut request = host.request();
        request.refusal_block_kept = Some(&kept);
        let shed = proto::Shed {
            reason: proto::ShedReason::FlowLimit.into(),
            emptied_by: name.to_owned(),
            retry_after_secs: 7,
            amount: sent.into(),
            ..proto::Shed::default()
        };
        let told = Answer::Decision(proto::Decision {
            outcome: Some(Told::Shed(shed)),
            ..proto::Decision::default()
        });
        let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
        assert!(asked.place(&request).is_err(), "a shed");
        assert_eq!(answer(request.refusal_block()), read, "{name}: {sent:?}");
    }
    assert_eq!(host.request().refusal_block(), None, "no cell is lent");
    assert!(silent(&mut peer), "a refusal holds no lease");
}

/// A controller's refusal reads the block of the binding that the request's
/// whole prompt finds in its host's document, whatever the host's own
/// estimate of the prompt's uncached tokens. The host's one binding takes
/// a request of 512 uncached tokens or more, under an admission whose
/// limit writes a block. A worker's cache events store the request's
/// prompt whole, so the host's own estimate of it lies under that bound
/// and finds no binding. Its controller decided by an estimate of its own
/// and refused under the limit. The block is the limit's, and not the
/// kind's own answer of a request that no binding takes.
#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_reads_the_block_that_the_whole_prompt_finds() {
    use kv_index::ChainIndex;

    use super::{prompt_entry, request_match::Hands};
    use crate::{
        document::spec::{AppliedSpec, Bounds},
        engine::RefusalBlock,
        stages::registry::StageRegistry,
    };

    let written = serde_json::json!({ "status": 529, "headers": { "x-busy": "tokens" } });
    let admission = serde_json::json!({ "rate_limits": [
        { "by": "admission", "tokens_per_minute": 1000, "mode": "enforce", "refusal": written },
    ]});
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let admission = serde_json::from_value(admission).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let cold = Bounds {
        min: Some(512),
        max: None,
    };
    document.bindings[0].matcher.uncached_tokens = Some(cold);
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .asking_by_placing_calls()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));

    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::of(engine, 2, &peer);
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(host.engine, &index, host.workers[0].as_ref(), &long);

    let kept: Cell<Option<RefusalBlock>> = Cell::new(None);
    let mut request = host.request();
    request.prompt.tokens = Some(&long);
    request.refusal_block_kept = Some(&kept);
    let shed = proto::Shed {
        reason: proto::ShedReason::FlowLimit.into(),
        emptied_by: ADMISSION_LIMIT.to_owned(),
        retry_after_secs: 7,
        amount: proto::LimitAmount::Tokens.into(),
        ..proto::Shed::default()
    };
    let told = Answer::Decision(proto::Decision {
        outcome: Some(Told::Shed(shed)),
        ..proto::Decision::default()
    });
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    assert!(asked.place(&request).is_err(), "a shed");
    let block = request.refusal_block();
    let answer = block.map(|block| (block.status().as_u16(), block.headers().len()));
    assert_eq!(answer, Some((529, 1)), "the limit's block");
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
            "share": 0.5,
            "rate_limits": [{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]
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
        would_refuse: 0,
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

/// The release of both sides of the answer's lease in one, under `reason`.
fn released_whole(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Unspecified.into(),
    })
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

/// A host's engine whose document binds an encode request's plan: its own
/// decision places such a request.
fn encoding() -> InProcess {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    engine_of(&document)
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

/// The name a call out of turn is refused by.
fn out_of_turn(refused: DecodeRefused) -> Unplaced {
    Unplaced::Refused(DecisionRefused::Decode(refused))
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
