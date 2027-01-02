//! Each unanswered `Host::frame` ask holds its ID and uses one credit, so pending asks need
//! distinct IDs.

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
mod half_snapshot;
mod held_lists;
mod pairs;
mod placed_by_host;
mod profiles;
mod put_out;
mod vetoes;

const ID: &str = "\u{1}";
const WAIT: Duration = Duration::from_millis(200);
const PATIENCE: Duration = Duration::from_secs(20);
const LEASE: u64 = 73;
/// Allow ordinary tests to finish within the dispatch span. It starts at frame creation,
/// so a zero span in a deadline test expires immediately.
const SPAN_MS: u32 = 60_000;

struct Host {
    engine: &'static InProcess,
    link: Link,
    store: MemoryStore,
    objects: Objects<Members>,
    rows: Vec<WorkerId>,
    workers: Arc<[Arc<dyn Worker>]>,
    list: PublishedList,
}

impl Host {
    fn of(engine: InProcess, workers: usize, peer: &Peer) -> Self {
        Self::serving(engine, workers, peer, |_| vec![MODEL.to_owned()])
    }

    fn serving(
        engine: InProcess,
        workers: usize,
        peer: &Peer,
        models: impl Fn(usize) -> Vec<String>,
    ) -> Self {
        let reach = |_| (WireModes::HTTP, Reachability::Any);
        Self::reached(engine, workers, peer, models, reach)
    }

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

    fn new(workers: usize, peer: &Peer) -> Self {
        Self::of(preset("round_robin"), workers, peer)
    }

    fn request(&self) -> PlaceRequest<'_> {
        PlaceRequest {
            request_id: Some(ID),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(self.list.lent()))
        }
    }

    fn ask(&self, request: &PlaceRequest<'_>) -> impl Future<Output = Asked<'_, Members>> + Send {
        self.engine
            .place_asked(&self.link, &self.objects, request, WAIT)
    }

    async fn asked(
        &self,
        peer: &mut Peer,
        request: &PlaceRequest<'_>,
        told: Answer,
    ) -> (proto::RequestFacts, Asked<'_, Members>) {
        let (sent, asked) = self.asked_beside(peer, request, told, None).await;
        (sent.facts.expect("the request's facts"), asked)
    }

    async fn asked_beside(
        &self,
        peer: &mut Peer,
        request: &PlaceRequest<'_>,
        told: Answer,
        beside: Option<proto::EncodePlaced>,
    ) -> (proto::DecideRequest, Asked<'_, Members>) {
        self.answered(peer, self.ask(request), told, beside).await
    }

    async fn answered<T>(
        &self,
        peer: &mut Peer,
        ask: impl Future<Output = T>,
        told: Answer,
        beside: Option<proto::EncodePlaced>,
    ) -> (proto::DecideRequest, T) {
        let answers = async {
            let sent = peer.requests.next().await.expect("an ask went out");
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

    fn frame(&self, peer: &mut Peer, request: &PlaceRequest<'_>) -> proto::DecideRequest {
        assert!(poll(pin!(self.ask(request))).is_pending(), "the ask waits");
        let sent = poll(pin!(peer.requests.next()));
        let Poll::Ready(Some(sent)) = sent else {
            panic!("an ask went out");
        };
        sent
    }

    fn decided_itself(&self, placement: &Placement<'_>) -> bool {
        let listed = |worker: &Arc<dyn Worker>| Arc::ptr_eq(worker, &placement.worker);
        placement.profile == "round_robin"
            && placement.owes_events() == self.link.stands()
            && self.workers.iter().any(listed)
            && ready(placement.worker.as_ref())
    }
}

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
        refusal: None,
        peer_source: None,
    })
}

async fn report(peer: &mut Peer) -> Frame {
    let next = timeout(PATIENCE, peer.reports.next()).await;
    let report = next.expect("a report was queued");
    report.and_then(|report| report.frame).expect("a frame")
}

fn silent(peer: &mut Peer) -> bool {
    poll(pin!(peer.reports.next())).is_pending()
}

fn sent(placement: Placement<'_>) -> Placement<'_> {
    let owed = placement.without_controller();
    let answer = Placed::from(Arc::clone(&placement.worker)).counting(owed);
    answer.take_count().count();
    placement
}

fn released(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Single.into(),
    })
}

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

#[tokio::test(start_paused = true)]
async fn a_target_that_does_not_hold_is_passed_over() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let host = Host::new(4, &peer);
    let told = pick_of(&[host.rows[0], host.rows[1], host.rows[2], host.rows[3]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;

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

/// The old object's lock stalls the registry write after the new entry appears.
/// Looking up the new row there could still return the old object.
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
        // Unlock on timeout too, so waiting on that write fails the test without hanging it.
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

#[tokio::test(start_paused = true)]
async fn a_request_its_host_placed_under_no_lease_counts_its_send_and_tells_its_end() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::of(preset("power_of_two"), 3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let mut placement = asked.place(&host.request()).expect("a placement");
    assert!(placement.owes_events(), "its send and its end");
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

fn told_of(frame: Frame) -> proto::Completed {
    let Frame::Completed(told) = frame else {
        panic!("a completion: {frame:?}");
    };
    told
}

fn paired() -> InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    engine_of(&document)
}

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

#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_under_a_limit_names_its_amount() {
    use crate::engine::LimitAmount;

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

#[tokio::test(start_paused = true)]
async fn a_controllers_refusal_writes_no_block() {
    use crate::{
        document::spec::AppliedSpec,
        engine::{decision::ADMISSION, RefusalBlock},
        stages::registry::StageRegistry,
    };

    let written = serde_json::json!({ "status": 529, "headers": { "x-busy": "requests" } });
    let admission = serde_json::json!({ "rate_limits": [
        { "by": "admission", "requests_per_minute": 1, "mode": "enforce", "refusal": written },
    ]});
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let admission = serde_json::from_value(admission).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));

    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::of(engine, 2, &peer);
    let kept: [Cell<Option<RefusalBlock>>; 2] = Default::default();
    let mut request = host.request();
    request.refusal_block_kept = Some(&kept[0]);
    drop(host.engine.place(&request).expect("a placement"));
    assert!(host.engine.place(&request).is_err(), "the host's limit");
    let own = request.refusal_block().map(|block| block.status().as_u16());
    assert_eq!(own, Some(529), "the block of the host's own limit");
    request.refusal_block_kept = Some(&kept[1]);
    for (reason, name, sent) in [
        (
            proto::ShedReason::FlowLimit,
            ADMISSION_LIMIT,
            proto::LimitAmount::Requests,
        ),
        (
            proto::ShedReason::FlowLimit,
            ADMISSION,
            proto::LimitAmount::Unspecified,
        ),
        (
            proto::ShedReason::FlowLimit,
            "capacity",
            proto::LimitAmount::Unspecified,
        ),
        (
            proto::ShedReason::Saturated,
            "not-overloaded",
            proto::LimitAmount::Unspecified,
        ),
    ] {
        let shed = proto::Shed {
            reason: reason.into(),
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
        assert_eq!(request.refusal_block(), None, "{name}: {sent:?}");
    }
    assert!(silent(&mut peer), "a refusal holds no lease");
}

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

#[tokio::test(start_paused = true)]
async fn the_one_placing_call_places_by_an_answer_as_the_second_half_does() {
    for by_one_call in [false, true] {
        let mut peer = Peer::new(4);
        peer.read_hello().await;
        let host = Host::new(2, &peer);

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

#[tokio::test(start_paused = true)]
async fn the_host_decides_where_its_controller_gives_no_answer() {
    let mut peer = Peer::new(2);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    let placement = asked.place(&host.request()).expect("a placement");
    assert!(host.decided_itself(&placement));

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

/// Half the enforced limit gives the host one request per minute.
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

    // Timing out on the link leaves the ID in flight until the answer arrives.
    let late = timeout(PATIENCE, host.ask(&host.request()));
    let asked = late.await.expect("the wait ends the ask");
    assert!(matches!(asked.unavailable(), Some(Unavailable::Late)));
    let asked = host.ask(&host.request()).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::InFlight)));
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

    let no_list = PlaceRequest::of(MODEL, WorkerLists::None);
    assert!(host.ask(&no_list).await.unavailable().is_none());
    assert!(poll(pin!(peer.requests.next())).is_pending(), "it stayed");

    peer.end_session().await;
    let asked = host.ask(&host.request()).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
    assert!(host.ask(&no_list).await.unavailable().is_none());

    let mut peer = Peer::new(3);
    peer.read_hello().await;
    let ring = "consistent_hashing";
    let document = PolicySpec::epd_presets("round_robin", ring, ring).expect("the presets");
    let pair = PairHost::of(engine_of(&document), 2, 2, &peer);
    let host = &pair.host;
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
    let sent = host.frame(&mut peer, &naming);
    assert_eq!((sent.named_worker, sent.encode.is_some()), (Some(1), true));
    peer.end_session().await;
    let ended = host.ask(&naming).await;
    assert!(matches!(ended.unavailable(), Some(Unavailable::Ended)));
    let no_header: [(&str, &str); 0] = [];
    let unnamed = PlaceRequest {
        headers: &no_header,
        ..naming
    };
    let asked = host.ask(&unnamed).await;
    assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
}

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

fn spanning(told: Answer, span_ms: u32) -> Answer {
    let Answer::Decision(mut told) = told else {
        panic!("a pick is a decision");
    };
    for lease in &mut told.leases {
        lease.dispatch_ttl_ms = span_ms;
    }
    Answer::Decision(told)
}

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

    let late = spanning(pick_of(&[WorkerId(999)]), 0);
    let (_, asked) = host.asked(&mut peer, &host.request(), late).await;
    let (placed, gave_up) = asked.place_saying(&host.request());
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    let mut placement = placed.expect("the host's own");
    assert!(host.decided_itself(&placement));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    tells_its_one_end(&host, &mut peer, &mut placement).await;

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

struct PairHost {
    host: Host,
    sides: usize,
    prefills: PublishedList,
    decodes: PublishedList,
    encoders: PublishedList,
    classes: PartnerClasses,
}

impl PairHost {
    fn new(sides: usize, peer: &Peer) -> Self {
        Self::with_encoders(sides, 0, peer)
    }

    fn with_encoders(sides: usize, encoders: usize, peer: &Peer) -> Self {
        Self::of(preset("round_robin"), sides, encoders, peer)
    }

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

    fn paired_with_all(mut self) -> Self {
        let all: Vec<u32> = (0..).take(self.sides).collect();
        let partners = (0..self.sides).map(|_| &all[..]);
        self.classes = PartnerClasses::number(self.sides, partners);
        self
    }

    fn encoder(&self, place: usize) -> (WorkerId, &Arc<dyn Worker>) {
        let at = 2 * self.sides + place;
        (self.host.rows[at], &self.host.workers[at])
    }

    fn lists<'a>(&'a self, admission: &'a dyn PairAdmission) -> PairLists<'a> {
        PairLists::of(
            self.prefills.lent(),
            self.decodes.lent(),
            &self.classes,
            admission,
        )
    }

    fn request<'a>(id: &'a str, lists: PairLists<'a>) -> PlaceRequest<'a> {
        PlaceRequest {
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists))
        }
    }

    fn rows(&self, place: usize) -> (WorkerId, WorkerId) {
        (self.host.rows[place], self.host.rows[self.sides + place])
    }

    fn workers(&self, place: usize) -> (&Arc<dyn Worker>, &Arc<dyn Worker>) {
        let (prefills, decodes) = (&self.host.workers, &self.host.workers[self.sides..]);
        (&prefills[place], &decodes[place])
    }
}

fn pairs_of(rows: &[(WorkerId, WorkerId)]) -> Answer {
    pairs_under(rows, &[proto::Side::Prefill, proto::Side::Decode])
}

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
        refusal: None,
        peer_source: None,
    })
}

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

fn released_whole(reason: Reason) -> Frame {
    Frame::Released(proto::Released {
        what: Some(proto::released::What::LeaseId(LEASE)),
        reason: reason.into(),
        side: proto::Side::Unspecified.into(),
    })
}

fn placed_on(rows: &[WorkerId], one: bool) -> proto::EncodePlaced {
    let encoder = |row: &WorkerId| proto::Target {
        id: row.0,
        dp_rank: 0,
        pair: None,
    };
    proto::EncodePlaced {
        encoders: rows.iter().map(encoder).collect(),
        one,
        overload_lifted: false,
    }
}

const HANDS: EncoderFacts = EncoderFacts {
    class: 1,
    handoff: EncodeHandoff::Rendezvous,
    references: false,
};

fn encoding() -> InProcess {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut document = presets.expect("presets");
    document.generation = 1;
    engine_of(&document)
}

fn again(pair: &PairHost) -> PlaceRequest<'_> {
    PlaceRequest {
        decode_again: true,
        ..PairHost::request(ID, pair.lists(&Open))
    }
}

fn later() -> InProcess {
    let mut document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    engine_of(&document)
}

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

fn out_of_turn(refused: DecodeRefused) -> Unplaced {
    Unplaced::Refused(DecisionRefused::Decode(refused))
}

const TOLD: u32 = 16_777_218;
const TOLD_OTHER: u32 = 16_777_217;

fn held_host(peer: &Peer, rows: [(u32, u32, u32); 3]) -> (Host, PublishedList) {
    let host = Host::stating(preset("round_robin"), 3, peer, |at, facts| {
        (facts.wire_number, facts.demand_facts.runtime) = (rows[at].0, rows[at].1);
    });
    let list = numbered(&host.workers, &rows.map(|(_, _, own)| own));
    (host, list)
}

fn numbered(workers: &Arc<[Arc<dyn Worker>]>, own: &[u32]) -> PublishedList {
    let mut own = own.iter();
    PublishedList::with_facts(Arc::clone(workers), |_| {
        let mut facts = FixedFacts::default();
        facts.demands.runtime = *own.next().expect("a number a worker");
        facts
    })
}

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

fn demanded(sent: proto::DecideRequest) -> u32 {
    sent.demands.map_or(0, |demands| demands.runtime)
}

#[tokio::test(start_paused = true)]
async fn a_held_request_is_asked_by_the_number_its_controller_reads_the_held_rows_by() {
    let mut peer = Peer::speaking(9, 3);
    peer.read_hello().await;
    let rows = [(TOLD, 0, 5), (TOLD, 0, 5), (TOLD_OTHER, 0, 9)];
    let (host, list) = held_host(&peer, rows);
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

    let rows = [(TOLD, 7, 7), (TOLD, 7, 7), (TOLD_OTHER, 8, 8)];
    let (host, list) = held_host(&peer, rows);
    assert_eq!(framed(&host, &mut peer, &list, 7, "f"), 7);
    let rows = [(TOLD, 7, 5), (TOLD, 7, 5), (TOLD_OTHER, 8, 9)];
    let (host, list) = held_host(&peer, rows);
    assert_eq!(framed(&host, &mut peer, &list, 5, "g"), 7);
}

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

    let rows = [(TOLD, 0, 5), (TOLD, 0, 5), (TOLD_OTHER, 0, 9)];
    let (host, list) = held_host(&peer, rows);
    let request = held_to(&list, 4);
    let asked = host.ask(&request).await;
    assert!(asked.unavailable().is_none(), "nobody held: no cause");
    assert!(poll(pin!(peer.requests.next())).is_pending(), "nobody held");
    assert!(asked.place(&request).is_err(), "nobody held: no placement");
}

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

    let told = pick_of(&[host.rows[1], host.rows[2]]);
    let (_, asked) = host.asked(&mut peer, &request, told).await;
    let moved = numbered(&host.workers, &[9, 9, 9]);
    let (placed, gave_up) = asked.place_saying(&held_to(&moved, 5));
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert!(placed.is_err(), "nobody held: no placement");
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
}

#[tokio::test(start_paused = true)]
async fn asked_session_survives_link_close_after_reply() {
    let mut peer = Peer::new(1);
    peer.read_hello().await;
    let session = peer.link.session().expect("open session");
    let host = Host::new(2, &peer);
    let mut ask = pin!(host.ask(&host.request()));
    assert!(poll(ask.as_mut()).is_pending(), "the ask waits");
    let sent = timeout(PATIENCE, peer.requests.next())
        .await
        .expect("request leaves")
        .expect("request frame");
    let [id] = sent.request_id[..] else {
        panic!("single-byte request id");
    };
    let next_term = host.link.term_floor() + 1;
    let shed = Answer::Decision(proto::Decision {
        outcome: Some(proto::decision::Outcome::Shed(proto::Shed {
            reason: proto::ShedReason::NoEndpoints.into(),
            emptied_by: "healthy".to_owned(),
            ..proto::Shed::default()
        })),
        ..proto::Decision::default()
    });
    peer.answer(id, next_term, shed);
    timeout(PATIENCE, async {
        while host.link.term_floor() < next_term {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("decide reader delivers reply");
    peer.end_session().await;
    assert_eq!(
        peer.link.session(),
        None,
        "link ended before waiter resumed"
    );
    let asked = timeout(PATIENCE, ask)
        .await
        .expect("delivered reply resolves");
    assert!(asked.shed_no_endpoints(), "delivered shed preserved");
    assert_eq!(
        asked.session(),
        Some(session),
        "answering session survives link close after reply"
    );
}

#[tokio::test(start_paused = true)]
async fn place_saying_without_fallback_never_runs_host_fallback() {
    let mut peer = Peer::new(4);
    peer.read_hello().await;
    let host = Host::new(3, &peer);

    // 1. Past deadline: releases with Abandoned, returns PastDeadline + Shed, no host fallback.
    let mut expired = pick_of(&[host.rows[0]]);
    if let Answer::Decision(ref mut dec) = expired {
        dec.leases[0].dispatch_ttl_ms = 0;
    }
    let (_, asked) = host.asked(&mut peer, &host.request(), expired).await;
    let (placed, gave_up) = asked.place_saying_without_fallback(&host.request());
    assert_eq!(gave_up, Some(GivenUp::PastDeadline));
    assert!(matches!(placed, Err(Unplaced::Shed { .. })));
    assert_eq!(report(&mut peer).await, released(Reason::Abandoned));
    assert!(silent(&mut peer));

    // 2. No target held: releases with CommitFailed, returns NoTargetHeld + Shed, no host fallback.
    let told = pick_of(&[WorkerId(999), host.rows[0]]);
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let admits = |worker: &dyn Worker| worker.url() != host.workers[0].url();
    let blocked = PlaceRequest {
        admits: Some(&admits),
        ..host.request()
    };
    let (placed, gave_up) = asked.place_saying_without_fallback(&blocked);
    assert_eq!(gave_up, Some(GivenUp::NoTargetHeld));
    assert!(matches!(placed, Err(Unplaced::Shed { .. })));
    assert_eq!(report(&mut peer).await, released(Reason::CommitFailed));
    assert!(silent(&mut peer));

    // 3. Unanswered (Busy): leaves gave_up None, returns Shed without fallback or reports.
    let busy = Answer::Busy(proto::Busy::default());
    let (_, asked) = host.asked(&mut peer, &host.request(), busy).await;
    assert!(asked.by_host().is_some());
    let (placed, gave_up) = asked.place_saying_without_fallback(&host.request());
    assert_eq!(gave_up, None);
    assert!(matches!(placed, Err(Unplaced::Shed { .. })));
    assert!(silent(&mut peer));
}

#[tokio::test(start_paused = true)]
async fn a_controllers_peer_source_reaches_placed_and_drops_on_alternate_or_absent() {
    use crate::engine::PeerSource;

    let mut peer = Peer::new(8);
    peer.read_hello().await;
    let host = Host::new(3, &peer);
    let wire_peer = |endpoint: &str, tokens: u32| {
        Some(Box::new(proto::PeerSource {
            endpoint: endpoint.to_owned(),
            tokens,
        }))
    };

    // 1. Leased single pick carries peer_source through Placed::try_from.
    let mut told = pick_of(&[host.rows[0], host.rows[1]]);
    if let Answer::Decision(ref mut dec) = told {
        dec.peer_source = wire_peer("holder:7100", 2048);
    }
    let (_, asked) = host.asked(&mut peer, &host.request(), told).await;
    let placement = asked.place(&host.request()).expect("single placed");
    let placed = Placed::try_from(placement).expect("single Placed");
    assert_eq!(
        placed.peer_source(),
        Some(&PeerSource::new("holder:7100".into(), 2048))
    );

    // 2. Unleased pick still carries peer_source through Placed::try_from.
    let mut unleased = pick_of(&[host.rows[0]]);
    if let Answer::Decision(ref mut dec) = unleased {
        dec.leases.clear();
        dec.peer_source = wire_peer("holder:7100", 4096);
    }
    let (_, asked) = host.asked(&mut peer, &host.request(), unleased).await;
    let placement = asked.place(&host.request()).expect("unleased placed");
    let placed = Placed::try_from(placement).expect("unleased Placed");
    assert_eq!(
        placed.peer_source(),
        Some(&PeerSource::new("holder:7100".into(), 4096))
    );

    // 3. Alternate target fallback (index 1, different worker id) drops peer_source.
    let mut alt = pick_of(&[host.rows[0], host.rows[1]]);
    if let Answer::Decision(ref mut dec) = alt {
        dec.peer_source = wire_peer("holder:7100", 2048);
    }
    let (_, asked) = host.asked(&mut peer, &host.request(), alt).await;
    let admits = |worker: &dyn Worker| worker.url() != host.workers[0].url();
    let req = PlaceRequest {
        admits: Some(&admits),
        ..host.request()
    };
    let placement = asked.place(&req).expect("alternate placed");
    assert!(Arc::ptr_eq(&placement.worker, &host.workers[1]));
    let placed = Placed::try_from(placement).expect("alternate Placed");
    assert_eq!(placed.peer_source(), None);

    // 4. Older controller omitting peer_source and malformed hints stay None.
    for malformed in [None, wire_peer("", 2048), wire_peer("holder:7100", 0)] {
        let mut bare = pick_of(&[host.rows[0]]);
        if let Answer::Decision(ref mut dec) = bare {
            dec.peer_source = malformed;
        }
        let (_, asked) = host.asked(&mut peer, &host.request(), bare).await;
        let placement = asked.place(&host.request()).expect("compat placed");
        let placed = Placed::try_from(placement).expect("compat Placed");
        assert_eq!(placed.peer_source(), None);
    }

    // 5. PD pair carries peer_source onto PlacedPair.decode for WorkerSelection::Disaggregated.
    let pair_host = PairHost::new(2, &peer);
    let mut paired = pairs_of(&[pair_host.rows(0)]);
    if let Answer::Decision(ref mut dec) = paired {
        dec.peer_source = wire_peer("decode:7100", 3072);
    }
    let pair_req = PairHost::request(ID, pair_host.lists(&Open));
    let (_, asked) = pair_host.host.asked(&mut peer, &pair_req, paired).await;
    let placement = asked.place(&pair_req).expect("pair placed");
    let pair = PlacedPair::by_engine(placement, Stated::nothing()).expect("PlacedPair");
    assert_eq!(
        pair.decode.peer_source(),
        Some(&PeerSource::new("decode:7100".into(), 3072))
    );
}
