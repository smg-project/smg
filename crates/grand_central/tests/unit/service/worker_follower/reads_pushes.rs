//! A keeper's reader of the documents its controller pushes
//! ([`LinkKeeper::read_pushes`]): the reader's life is the keeper's.

use std::{
    net::{Ipv4Addr, SocketAddr},
    pin::pin,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::channel,
        Arc,
    },
    time::Duration,
};

use parking_lot::Mutex;
use tokio::{
    net::TcpSocket,
    runtime::Builder,
    sync::{mpsc::unbounded_channel, watch},
    time,
};

use super::{
    framed, keeping, operator, quiet, settings, until, Leading, LinkKeeper, Serving, WAIT,
    WELCOMED_AMONG,
};
use crate::{
    document::{
        operator::{
            test_support::{Logged, LEAST_LOAD, RANDOM},
            Format,
        },
        spec::{AppliedSpec, Digest, PolicySpec},
    },
    engine::InProcess,
    service::proto,
    stages::StageRegistry,
    store::{MemoryStore, StaleGeneration},
};

/// `document` as the stock stages validate it under the number 1.
fn validated(document: &str) -> AppliedSpec {
    let mut read = Format::Yaml
        .read(document.as_bytes())
        .expect("the fixture reads");
    read.generation = 1;
    AppliedSpec::validate_in(&read, &StageRegistry::builtin(), &[])
        .expect("the stock stages hold it")
}

/// An engine under `document` for the life of the process, as a host's
/// start answers one.
pub(super) fn engine_under(document: &str) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(validated(document))))
}

/// The number and the digest of the document `engine` runs.
fn runs(engine: &InProcess) -> (u64, Option<Digest>) {
    let spec = engine.spec();
    (spec.generation(), spec.digest())
}

/// A host's function that applies each document on `engine`. It holds a
/// clone of `held` for as long as a reader keeps the function: the count
/// falls to one where the reader's thread has ended, and where a call
/// dropped the function unused.
fn applying(
    engine: &'static InProcess,
    held: &Arc<()>,
) -> impl FnMut(PolicySpec, AppliedSpec) -> Result<(), StaleGeneration> + Send + 'static {
    let kept = (engine, Arc::clone(held));
    move |_, spec| {
        let (engine, _held) = &kept;
        engine.apply(spec)
    }
}

/// A keeper over a store of its own whose controller is never there: the
/// address of a socket that listens to nobody, kept with the keeper.
fn keeping_nobody() -> (LinkKeeper, TcpSocket) {
    let socket = TcpSocket::new_v4().unwrap();
    socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .unwrap();
    let address = socket.local_addr().unwrap();
    let (keeper, _) = keeping(settings(address), &Arc::new(MemoryStore::new()));
    (keeper, socket)
}

/// A file that holds `document`, for a controller to run.
pub(super) fn spec_file(document: &str) -> tempfile::NamedTempFile {
    let file = tempfile::NamedTempFile::new().expect("a policy file");
    std::fs::write(file.path(), document).expect("the document is written");
    file
}

/// The answer the test gateway gave where it took the controller's first
/// document, as the controller's spec read call lists it.
pub(super) fn taken() -> proto::GatewayAckRow {
    proto::GatewayAckRow {
        gateway_id: "test-gateway".to_owned(),
        generation: 1,
        accepted: true,
        error: String::new(),
    }
}

/// Asks `controller` for the answers its gateways gave its pushed
/// documents until `wanted` reads them. A gateway has a row there while
/// its session stands and it gave an answer.
pub(super) async fn answers(
    controller: &mut Serving,
    what: &str,
    wanted: impl Fn(&[proto::GatewayAckRow]) -> bool,
) {
    let listed = async {
        loop {
            let read = operator(proto::GetPolicySpecRequest::default());
            let answer = controller.control.get_policy_spec(read).await;
            if wanted(&answer.expect("the spec read call").into_inner().acks) {
                break;
            }
            time::sleep(Duration::from_millis(20)).await;
        }
    };
    time::timeout(WAIT, listed)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// The lines this thread logs from here on, and what keeps them taken. A
/// second subscriber stays registered beside the taker: with one alone a
/// line is on or off by the thread that reaches it first.
fn logged() -> (Logged, impl Sized) {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let taken = tracing::subscriber::set_default(subscriber);
    (lines, (beside, taken))
}

/// How often `words` stand in the lines taken.
fn said(lines: &Logged, words: &str) -> usize {
    let taken = String::from_utf8(lines.0.lock().clone()).expect("the lines are text");
    taken.matches(words).count()
}

/// A keeper's reader puts the document its controller pushes in force on
/// the host's engine, under that engine's next number, and the controller
/// holds the gateway's answer. The stop returns once the reader's thread
/// has ended: the host's function is dropped by then. The session ends
/// with the keeper, and the controller lists no gateway.
#[tokio::test]
async fn a_keepers_reader_puts_a_pushed_document_in_force_and_answers_its_controller() {
    let file = spec_file(RANDOM);
    let mut controller = Serving::running(Some(file.path())).await;
    let engine = engine_under(LEAST_LOAD);
    let held = Arc::new(());
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(controller.address), &store);
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        applying(engine, &held),
    );

    let pushed = (2, validated(RANDOM).digest());
    until("the pushed document in force", || runs(engine) == pushed).await;
    answers(&mut controller, "the gateway's answer", |acks| {
        acks == [taken()]
    })
    .await;

    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns");
    assert_eq!(
        Arc::strong_count(&held),
        1,
        "the function went with the thread"
    );
    answers(&mut controller, "the session's end", <[_]>::is_empty).await;
    controller.stop().await;
}

/// What a reader's function leaves where it is dropped, at the end of the
/// reader's thread: whether the keeper's task stood then.
struct AtItsDrop {
    /// Closed once the keeper's task has ended.
    task: watch::Receiver<bool>,
    stood: Arc<Mutex<Option<bool>>>,
}

impl Drop for AtItsDrop {
    fn drop(&mut self) {
        *self.stood.lock() = Some(self.task.has_changed().is_ok());
    }
}

/// A push whose function runs when the stop is called is not cut. The
/// stop waits for it, the document is in force, and the answer rides the
/// session to the controller. The reader ends ahead of the keeper's task:
/// that task still stood where the reader's thread ended, so a session
/// that ended under the push would have been dialed again for its answer.
/// The session ends with the link's last clone, here the case's own, and
/// the controller then lists no gateway.
#[tokio::test]
async fn a_push_in_hand_at_the_stop_is_answered_ahead_of_the_sessions_end() {
    let file = spec_file(RANDOM);
    let mut controller = Serving::running(Some(file.path())).await;
    let engine = engine_under(LEAST_LOAD);
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(controller.address), &store);
    let link = keeper.link().clone();
    let stood = Arc::new(Mutex::new(None));
    let at_its_drop = AtItsDrop {
        task: keeper.first_snapshot.clone(),
        stood: Arc::clone(&stood),
    };
    let (entered, mut enters) = unbounded_channel();
    let (release, released) = channel::<()>();
    let kept = (at_its_drop, entered, released);
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        move |_, spec| {
            // The function says that it runs, and waits for the case's word.
            let (_at_its_drop, entered, released) = &kept;
            let _ = entered.send(());
            let _ = released.recv();
            engine.apply(spec)
        },
    );
    time::timeout(WAIT, enters.recv())
        .await
        .expect("the push reaches the host's function")
        .expect("the reader holds the function");

    let mut stopping = pin!(keeper.stop());
    let waits = time::timeout(Duration::from_millis(200), &mut stopping).await;
    assert!(waits.is_err(), "the stop waits for the push in hand");
    release.send(()).expect("the function waits for the word");
    time::timeout(WAIT, stopping)
        .await
        .expect("the stop returns behind the push");
    assert_eq!(
        *stood.lock(),
        Some(true),
        "the reader's thread ended, and ahead of the keeper's task"
    );
    assert_eq!(runs(engine), (2, validated(RANDOM).digest()));

    answers(&mut controller, "the answer to the push in hand", |acks| {
        acks == [taken()]
    })
    .await;
    drop(link);
    answers(&mut controller, "the session's end", <[_]>::is_empty).await;
    controller.stop().await;
}

/// A keeper dropped unstopped ends its reader too, without the wait a stop
/// makes: the reader's thread is told, and lets go of the host's function.
#[tokio::test]
async fn a_keeper_dropped_unstopped_ends_its_reader() {
    let (mut keeper, _socket) = keeping_nobody();
    let engine = engine_under(LEAST_LOAD);
    let held = Arc::new(());
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        applying(engine, &held),
    );
    time::sleep(Duration::from_millis(100)).await;
    assert_eq!(Arc::strong_count(&held), 2, "the reader stands");

    drop(keeper);
    until("the reader's end", || Arc::strong_count(&held) == 1).await;
}

/// A runtime that ends under a keeper that still stands is not held by the
/// keeper's reader. A blocking thread cannot be aborted, and a runtime's
/// end waits for each one: the reader's thread is told where the runtime
/// drops the task that waits for it.
#[test]
fn a_runtime_that_ends_under_a_standing_keeper_is_not_held_by_its_reader() {
    let runtime = Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let held = Arc::new(());
    let standing = runtime.block_on(async {
        let (mut keeper, socket) = keeping_nobody();
        let engine = engine_under(LEAST_LOAD);
        keeper.read_pushes(
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            applying(engine, &held),
        );
        // The reader's thread is at its wait by the runtime's end: one
        // that never started would hold nothing.
        time::sleep(Duration::from_millis(100)).await;
        (keeper, socket)
    });
    assert_eq!(Arc::strong_count(&held), 2, "the reader stands");

    let (ended, end) = channel();
    std::thread::spawn(move || {
        drop(runtime);
        let _ = ended.send(());
    });
    end.recv_timeout(WAIT)
        .expect("the runtime ends under a keeper that stands");
    assert_eq!(Arc::strong_count(&held), 1, "the thread ended with it");
    drop(standing);
}

/// One reader a link: a second call starts no reader, drops its function
/// unused and says so in one warning. The first reader stands until the
/// keeper's stop.
#[tokio::test]
async fn a_second_call_starts_no_second_reader_and_drops_its_function_unused() {
    let (lines, _taken) = logged();
    let (mut keeper, _socket) = keeping_nobody();
    let engine = engine_under(LEAST_LOAD);
    let (first, second) = (Arc::new(()), Arc::new(()));
    for held in [&first, &second] {
        keeper.read_pushes(
            engine,
            StageRegistry::builtin(),
            Vec::new(),
            applying(engine, held),
        );
    }
    assert_eq!(Arc::strong_count(&second), 1, "dropped unused");
    assert_eq!(Arc::strong_count(&first), 2, "the first reader stands");
    let warnings = said(&lines, "a second reader is not started");
    assert_eq!(warnings, 1, "one warning");

    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns");
    assert_eq!(
        Arc::strong_count(&first),
        1,
        "the function went with the thread"
    );
}

/// The frame of a leader's session that pushes `document` under
/// `generation`.
fn pushing(generation: u64, document: &str) -> proto::ControllerFrame {
    let push = proto::SpecPush {
        generation,
        document: document.as_bytes().to_vec(),
        format: "yaml".to_owned(),
        ..Default::default()
    };
    proto::ControllerFrame {
        term: 1,
        frame: Some(proto::controller_frame::Frame::Spec(push)),
        ..Default::default()
    }
}

/// One run of a stop under a push that waits behind the one in hand, on
/// the session of a leader played by hand. The leader pushes its next
/// document while the host's function holds the first, the stop is
/// called, and the function is let go. Answers how often the function ran
/// by the stop's return, and what the engine runs then.
async fn a_stop_with_a_push_waiting() -> (usize, (u64, Option<Digest>)) {
    let mut leader = Leading::start(|_| quiet()).await;
    let engine = engine_under(LEAST_LOAD);
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(leader.address), &store);
    let link = keeper.link().clone();
    let session = leader.session().await;
    let push = |generation, document| {
        let frame = http_body::Frame::data(framed([pushing(generation, document)]));
        session.send(Ok(frame)).expect("the session stands");
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let (entered, mut enters) = unbounded_channel();
    let (release, released) = channel::<()>();
    let kept = (Arc::clone(&calls), entered, released);
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        move |_, spec| {
            // The function counts its calls, says that it runs, and waits
            // for the case's word. A second call finds the word's sender
            // gone and goes on at once.
            let (calls, entered, released) = &kept;
            calls.fetch_add(1, Ordering::SeqCst);
            let _ = entered.send(());
            let _ = released.recv();
            engine.apply(spec)
        },
    );
    push(1, RANDOM);
    time::timeout(WAIT, enters.recv())
        .await
        .expect("the first push reaches the host's function")
        .expect("the reader holds the function");

    // The leader's next document, pushed while the function holds the
    // first: the case's own reader of the link sees it arrive.
    push(2, LEAST_LOAD);
    let mut pushes = link.spec_pushes();
    let next = async {
        while let Some(push) = pushes.next().await {
            if push.generation == 2 {
                break;
            }
        }
    };
    time::timeout(WAIT, next)
        .await
        .expect("the next push waits on the link");

    // The stop is called, and its signal fired, ahead of the function's end.
    let mut stopping = pin!(keeper.stop());
    let waits = time::timeout(Duration::from_millis(10), &mut stopping).await;
    assert!(waits.is_err(), "the stop waits for the push in hand");
    release.send(()).expect("the function waits for the word");
    drop(release);
    time::timeout(WAIT, stopping)
        .await
        .expect("the stop returns behind the push in hand");
    (calls.load(Ordering::SeqCst), runs(engine))
}

/// A push that waits behind the one in hand is not read at a stop: the
/// stop returns behind the push in hand alone, the host's function ran
/// once, and the engine runs the push in hand. The reader hands its thread
/// back behind each push and looks at its stop first. A reader that hands
/// its thread back and looks at either first by chance reads the push that
/// waits at one stop in four, so the case stops thirty-two readers: such a
/// reader passes one trial in ten thousand.
#[tokio::test]
async fn a_push_that_waits_behind_the_one_in_hand_is_not_read_at_a_stop() {
    let in_hand = (1, (2, validated(RANDOM).digest()));
    for stop in 0..32 {
        let ran = a_stop_with_a_push_waiting().await;
        assert_eq!(
            ran, in_hand,
            "stop {stop}: the push that waited is not read"
        );
    }
}

/// A reader that ends by itself says so in one error line and is not
/// started again. The host's function panics at the controller's push: the
/// engine runs the document it ran, and the keeper's stop still returns
/// and says nothing more.
#[tokio::test]
async fn a_function_that_panics_ends_the_reader_with_one_error_line() {
    let (lines, _taken) = logged();
    let file = spec_file(RANDOM);
    let controller = Serving::running(Some(file.path())).await;
    let engine = engine_under(LEAST_LOAD);
    let ran = runs(engine);
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(controller.address), &store);
    keeper.read_pushes(engine, StageRegistry::builtin(), Vec::new(), |_, _| {
        panic!("the host's function panics")
    });
    let ended = "the reader of the controller's policy specs ended";
    until("the reader's error line", || said(&lines, ended) == 1).await;
    assert_eq!(runs(engine), ran, "the document in force stays");

    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns behind a reader that ended");
    assert_eq!(said(&lines, ended), 1, "one error line");
    assert_eq!(said(&lines, "did not end clean"), 0, "said once");
    controller.stop().await;
}

/// A function that panics under a stop is said too, once: the stop waits
/// for the push in hand, and returns behind one warning that the reader
/// did not end clean.
#[tokio::test]
async fn a_function_that_panics_under_a_stop_is_said_in_one_warning() {
    let (lines, _taken) = logged();
    let file = spec_file(RANDOM);
    let controller = Serving::running(Some(file.path())).await;
    let engine = engine_under(LEAST_LOAD);
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(controller.address), &store);
    let (entered, mut enters) = unbounded_channel();
    let (release, released) = channel::<()>();
    keeper.read_pushes(engine, StageRegistry::builtin(), Vec::new(), move |_, _| {
        let _ = entered.send(());
        let _ = released.recv();
        panic!("the host's function panics under a stop")
    });
    time::timeout(WAIT, enters.recv())
        .await
        .expect("the push reaches the host's function")
        .expect("the reader holds the function");

    let mut stopping = pin!(keeper.stop());
    let waits = time::timeout(Duration::from_millis(50), &mut stopping).await;
    assert!(waits.is_err(), "the stop waits for the push in hand");
    release.send(()).expect("the function waits for the word");
    time::timeout(WAIT, stopping)
        .await
        .expect("the stop returns behind the panic");
    assert_eq!(said(&lines, "did not end clean"), 1, "one warning");
    let ended = "the reader of the controller's policy specs ended";
    assert_eq!(
        said(&lines, ended),
        0,
        "and no line of a reader that ended by itself"
    );
    controller.stop().await;
}

/// The count of hosts that `engine`'s page shows as stated to it, and 0
/// where it shows none.
fn hosts(engine: &InProcess) -> u64 {
    let mut page = String::new();
    engine.render_series(&mut page);
    let shown = page
        .lines()
        .find_map(|line| line.strip_prefix("smg_policy_hosts "));
    shown.map_or(0, |count| count.parse().expect("a count"))
}

/// A keeper's reader states its controller's count of gateways to the
/// host's engine as its count of hosts, over the link that the keeper
/// dials: the count that the session's welcome states, then the one that a
/// frame with no member tells. A frame that states none, as a push of this
/// leader does, leaves the count standing.
#[tokio::test]
async fn a_keepers_reader_states_its_controllers_count_of_gateways_to_the_hosts_engine() {
    let mut leader = Leading::start(|_| quiet()).await;
    let engine = engine_under(LEAST_LOAD);
    let held = Arc::new(());
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(leader.address), &store);
    assert_eq!(hosts(engine), 0, "no count was stated");
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        applying(engine, &held),
    );
    let session = leader.session().await;
    let welcomed = u64::from(WELCOMED_AMONG);
    until("the welcome's count", || hosts(engine) == welcomed).await;

    let tell = |frame: proto::ControllerFrame| {
        let frame = http_body::Frame::data(framed([frame]));
        session.send(Ok(frame)).expect("the session stands");
    };
    let moved = proto::ControllerFrame {
        term: 1,
        gateways: Some(WELCOMED_AMONG + 2),
        ..Default::default()
    };
    tell(moved);
    until("the count that moved", || hosts(engine) == welcomed + 2).await;

    tell(pushing(1, RANDOM));
    let pushed = (2, validated(RANDOM).digest());
    until("the pushed document in force", || runs(engine) == pushed).await;
    assert_eq!(hosts(engine), welcomed + 2, "the count before stands");
    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns");
}

/// A document whose admission writes `share: auto` and takes requests.
const AUTO: &str = "apiVersion: smg.policy/v1\n\
    profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
    admissions:\n  shared:\n    share: auto\n    rate_limits:\n    \
    - by: admission\n      requests_per_minute: 600\n\
    bindings:\n- profile: default\n  admission: shared\n";

/// A keeper's reader says the word of a host that states a count of hosts
/// on the catalog its host hands over. So a pushed document whose
/// admission writes `share: auto` is put in force under a host that said
/// no such word, and the count that the leader's welcome states stands on
/// the engine's page beside it.
#[tokio::test]
async fn a_keepers_reader_takes_a_pushed_share_of_auto_under_a_catalog_that_said_no_count() {
    let mut leader = Leading::start(|_| quiet()).await;
    let engine = engine_under(LEAST_LOAD);
    let held = Arc::new(());
    let store = Arc::new(MemoryStore::new());
    let (mut keeper, _) = keeping(settings(leader.address), &store);
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        applying(engine, &held),
    );
    let session = leader.session().await;
    let frame = http_body::Frame::data(framed([pushing(1, AUTO)]));
    session.send(Ok(frame)).expect("the session stands");
    until("the pushed document in force", || runs(engine).0 == 2).await;
    assert_eq!(hosts(engine), u64::from(WELCOMED_AMONG));
    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns");
}
