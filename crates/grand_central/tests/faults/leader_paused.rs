//! A leader stopped with SIGSTOP and woken with SIGCONT: unlike a killed one, it can answer again.

use std::{collections::HashSet, io::Write, net::SocketAddr, ops::Range, time::Duration};

use smg_grand_central::service::proto::{
    self, busy, controller_frame, decide_answer::Answer, decision::Outcome, gateway_frame,
    grand_central_client::GrandCentralClient,
};
use tokio::{sync::mpsc, time};
use tonic::{codegen::tokio_stream::wrappers::ReceiverStream, transport::Channel, Code, Streaming};

use crate::{
    bed::{
        check_takeover, spec_text, stating, Controllers, Fleet, Replication, Takeover, OPERATOR,
    },
    by_deadline,
    leader_killed::{lost_under_load, until_confirmed, Loss, CASE},
    load::MODEL,
    replicas::ROOM,
};

const BUFFERED: Range<u8> = 1..17;

/// A gateway's two streams, read frame by frame: a gateway's client ends at the first refusal.
struct Probe {
    _frames: mpsc::Sender<proto::GatewayFrame>,
    session: Streaming<proto::ControllerFrame>,
    asks: Option<mpsc::Sender<proto::DecideRequest>>,
    answers: Streaming<proto::DecideAnswer>,
}

fn ask(id: u8) -> proto::DecideRequest {
    let mut facts = proto::RequestFacts::default();
    MODEL.clone_into(&mut facts.model);
    facts.budget_micros = 5_000_000;
    let mut ask = proto::DecideRequest::default();
    ask.request_id = vec![id];
    ask.facts = Some(facts);
    ask
}

impl Probe {
    /// Returns once the leader has picked a worker for its first request.
    async fn start(leader: SocketAddr) -> Self {
        let channel = Channel::from_shared(format!("http://{leader}")).expect("a uri");
        let channel = channel.connect().await.expect("the gateway listener");
        let mut client = GrandCentralClient::new(channel);
        let (frames, sent) = mpsc::channel(1);
        let mut hello = proto::Hello::default();
        OPERATOR.clone_into(&mut hello.gateway_id);
        (hello.protocol_min, hello.protocol_max) = (2, 2);
        let mut first = proto::GatewayFrame::default();
        first.frame = Some(gateway_frame::Frame::Hello(hello));
        frames.send(first).await.expect("an open session");
        let session = client.session(stating(ReceiverStream::new(sent))).await;
        let mut session = session.expect("a session").into_inner();
        let welcome = session.message().await.expect("a frame").expect("a frame");
        assert!(
            matches!(welcome.frame, Some(controller_frame::Frame::Welcome(_))),
            "{welcome:?}"
        );
        let (asks, asked) = mpsc::channel(BUFFERED.len());
        asks.send(ask(0)).await.expect("an open stream");
        let answers = client.decide(stating(ReceiverStream::new(asked))).await;
        let mut answers = answers.expect("a decide stream").into_inner();
        let picked = answers.message().await.expect("an answer").expect("one");
        assert!(
            matches!(&picked.answer, Some(Answer::Decision(made)) if matches!(made.outcome, Some(Outcome::Pick(_)))),
            "{picked:?}"
        );
        Self {
            _frames: frames,
            session,
            asks: Some(asks),
            answers,
        }
    }

    /// Sends the requests and ends the sending side, so the last answer ends the stream.
    async fn buffer(&mut self) {
        let asks = self.asks.take().expect("one batch");
        for id in BUFFERED {
            asks.send(ask(id)).await.expect("an open stream");
        }
    }

    /// Each request gets one answer, `Busy(NotLeader)`. The session aborts right after a `NotLeader`.
    async fn refused(mut self) {
        let deadline = time::Instant::now() + ROOM;
        let mut waiting: HashSet<_> = BUFFERED.map(|id| vec![id]).collect();
        while let Some(answer) = by_deadline(deadline, self.answers.message())
            .await
            .expect("the decide stream ends in time")
            .expect("the decide stream ends without an error")
        {
            let refused = match &answer.answer {
                Some(Answer::Credit(_)) => continue,
                Some(Answer::Busy(busy)) => busy.reason() == busy::Reason::NotLeader,
                _ => false,
            };
            assert!(
                refused && waiting.remove(&answer.request_id),
                "the old leader answered {answer:?}, waiting for {waiting:?}"
            );
        }
        assert!(waiting.is_empty(), "no answer to {waiting:?}");
        let mut told = false;
        let ended = loop {
            let next = by_deadline(deadline, self.session.message()).await;
            match next.expect("the session ends in time") {
                Ok(Some(frame)) => {
                    told = matches!(frame.frame, Some(controller_frame::Frame::NotLeader(_)));
                }
                Ok(None) => break None,
                Err(status) => break Some(status.code()),
            }
        };
        assert_eq!((told, ended), (true, Some(Code::Aborted)));
    }
}

/// Keeps the directory of the logs when the test fails.
async fn started() -> (tempfile::TempDir, Controllers, Fleet) {
    let mut dir = tempfile::tempdir().expect("a temp dir");
    dir.disable_cleanup(true);
    writeln!(
        std::io::stdout().lock(),
        "LEADER_PAUSED logs={}",
        dir.path().display()
    )
    .expect("stdout");
    let spec = dir.path().join("policy.yaml");
    std::fs::write(&spec, spec_text()).expect("the spec file");
    let controllers = Controllers::start(&spec, Replication::Copying).await;
    let controllers = controllers.expect("the controllers start");
    let workers = Fleet::start(1, Duration::ZERO, dir.path()).await;
    let workers = workers.expect("the mock worker");
    let ids = controllers.register(&workers.urls()).await;
    let ids = ids.expect("the registration");
    let copied = controllers.caught_up(&ids).await;
    copied.expect("the standby holds the worker");
    (dir, controllers, workers)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_leader_paused_past_its_renew_deadline_answers_nothing_under_its_old_term() {
    time::timeout(CASE, fenced()).await.expect("ends in time");
}

async fn fenced() {
    let (mut dir, mut controllers, _workers) = started().await;
    let mut probe = Probe::start(controllers.leader_address()).await;
    let paused = controllers
        .pause_leader(async |_| Ok(()), async || ())
        .await;
    let ((signal, ..), _) = paused.expect("the pause");
    // With no lease to read, the woken leader has only its own clock to go by.
    let lease = controllers.lease_path();
    let broken = lease.with_added_extension("broken");
    std::fs::write(&broken, "{").expect("a broken lease");
    std::fs::rename(&broken, lease).expect("the lease file");
    probe.buffer().await;
    let past = *signal.end() + controllers.election().renew_deadline;
    time::sleep_until(past.into()).await;
    let woken = controllers.resume_leader().await;
    woken.expect("the old leader wakes and does not lead");
    probe.refused().await;
    controllers.stays_deposed().await.expect("no claim to lead");
    dir.disable_cleanup(false);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_standby_takes_over_a_paused_leader_that_refuses_each_buffered_request_once_awake() {
    until_confirmed(taken_over).await;
}

async fn taken_over(attempt: u32) -> Takeover {
    let (mut dir, mut controllers, _workers) = started().await;
    let mut probe = Probe::start(controllers.leader_address()).await;
    let paused = controllers
        .pause_leader(async |_| Ok(()), async || ())
        .await;
    let ((_, wall, renewal_age), _) = paused.expect("the pause");
    probe.buffer().await;
    let acquired = controllers.wait_for_leader(wall).await;
    let acquired = acquired.expect("the standby leads");
    let logged = controllers.promotion_after(wall).await;
    let (led, unsynced) = logged.expect("the promotion log");
    let (_, takeover) = check_takeover(
        controllers.election(),
        Replication::Copying,
        unsynced,
        renewal_age,
        acquired..=led,
        attempt,
    )
    .expect("the takeover time");
    let woken = controllers.resume_leader().await;
    woken.expect("the old leader wakes and does not lead");
    probe.refused().await;
    controllers.stays_deposed().await.expect("no claim to lead");
    controllers.rejoined().await.expect("one new leader");
    dir.disable_cleanup(false);
    takeover
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "needs the smg program: cargo build -p smg"]
async fn two_gateways_under_load_keep_every_request_and_lease_through_a_leaders_pause() {
    lost_under_load(Replication::Copying, Loss::Paused).await;
}
