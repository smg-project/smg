//! A keeper's reader of the documents its controller pushes
//! ([`LinkKeeper::read_pushes`]): the reader's life is the keeper's.

use std::{
    net::{Ipv4Addr, SocketAddr},
    pin::pin,
    sync::{mpsc::channel, Arc},
    time::Duration,
};

use parking_lot::Mutex;
use tokio::{
    net::TcpSocket,
    runtime::Builder,
    sync::{mpsc::unbounded_channel, watch},
    time,
};

use super::{keeping, operator, settings, until, LinkKeeper, Serving, WAIT};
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
fn engine_under(document: &str) -> &'static InProcess {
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
fn spec_file(document: &str) -> tempfile::NamedTempFile {
    let file = tempfile::NamedTempFile::new().expect("a policy file");
    std::fs::write(file.path(), document).expect("the document is written");
    file
}

/// The answer the test gateway gave where it took the controller's first
/// document, as the controller's spec read call lists it.
fn taken() -> proto::GatewayAckRow {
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
async fn answers(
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
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // A second subscriber stays registered beside it: with one alone a
    // line is on or off by the thread that reaches it first.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let _kept = tracing::subscriber::set_default(subscriber);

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
    let said = String::from_utf8(lines.0.lock().clone()).unwrap();
    let warnings = said.matches("a second reader is not started").count();
    assert_eq!(warnings, 1, "one warning: {said}");

    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns");
    assert_eq!(
        Arc::strong_count(&first),
        1,
        "the function went with the thread"
    );
}
