use smg_worker::{
    connection::engine::NoConnector,
    health::liveness,
    identity::{basic::Worker, builder::BasicWorkerBuilder},
};

use super::{
    super::connection::connect,
    transport_hook::{
        arrived_reply, end_connection, health_check, holders, in_time, read_ok, reader, until,
        until_holders, Recorder, Tasks, CONNECTED, FAILED,
    },
    *,
};

/// A worker, and a channel to `peer` whose hook tells it what the worker's own hook tells it. The count
/// is of failed dials, each just before it is reported.
async fn watched(
    recorder: &Recorder,
    tasks: &Tasks,
    peer: &OkPeer,
) -> (Arc<dyn Worker>, Channel, Arc<AtomicUsize>) {
    let worker: Arc<dyn Worker> =
        Arc::new(BasicWorkerBuilder::<NoConnector>::new("grpc://127.0.0.1:1").build());
    let (recorder, told) = (recorder.clone(), Arc::clone(&worker));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        match state {
            TransportState::Connected => liveness::on_contact(&told),
            TransportState::Failed => liveness::on_contact_failed(&told, "transport"),
        }
        recorder.record(state);
    })));
    let mut ch =
        Channel::unconnected_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial).expect("channel");
    let failed_dials = Arc::new(AtomicUsize::new(0));
    let (failed, origin) = (Arc::clone(&failed_dials), ch.shared.origin.clone());
    let shared = Arc::get_mut(&mut ch.shared).expect("a new channel");
    shared.custom_dial = Some(Arc::new(move |deadline, owner| {
        let (failed, origin) = (Arc::clone(&failed), origin.clone());
        Box::pin(async move {
            let dialled = connect(&origin, deadline, None, None, owner).await;
            failed.fetch_add(usize::from(dialled.is_err()), Ordering::AcqRel);
            dialled
        })
    }));
    let first = ch.clone();
    tasks.run(async move { health_check(&first).await }).await;
    (worker, ch, failed_dials)
}

async fn load_poll(ch: &Channel) -> RecvBody {
    let poll = request("/s/GetLoads", tonic::body::Body::empty());
    call(&mut ch.clone(), poll)
        .await
        .expect("answer")
        .into_body()
}

fn failure_pending(worker: &Arc<dyn Worker>) -> bool {
    let state = worker.runtime_state().expect("runtime state");
    state.transport_failure_pending()
}

/// The connection ends while the hook hears of its confirmation, and a load poll fails with it. The next
/// poll redials, is answered, and tells the worker; the old connection's end, which waited for the hook,
/// must not follow it.
#[test]
fn a_worker_that_answered_a_poll_is_not_failed_by_the_connection_before() {
    in_time(async {
        let tasks = Tasks::new();
        for _ in 0..20 {
            // A peer of its own, so that the last connection the peer keeps is this one.
            let peer = OkPeer::start("127.0.0.1:0").await;
            let recorder = Recorder::default();
            let (worker, ch, _) = watched(&recorder, &tasks, &peer).await;
            let end = ch.shared.live().expect("live").end;
            let reply = arrived_reply(&ch).await;
            let mut stall = recorder.stall_next();
            let busy = reader(reply);
            stall.entered().await;
            let count = holders(&ch) + 1;
            end_connection(&peer).await;
            until_holders(&ch, count).await;
            liveness::on_contact_failed(&worker, "load poll");
            assert!(failure_pending(&worker));

            read_ok(load_poll(&ch).await).await;
            let live = ch.shared.live().expect("live").end;
            assert!(!Arc::ptr_eq(&live, &end), "answered on the old connection");
            liveness::on_contact(&worker);
            assert!(!failure_pending(&worker));
            drop(stall);
            busy.join().expect("busy reader");
            until("the end's turn", || holders(&ch) == 1).await;
            assert_eq!(recorder.states(), [CONNECTED]);
            assert!(!failure_pending(&worker));
        }
        tasks.stop();
    });
}

/// A load poll is answered, and the peer goes away for good before the answer is read. The end of the
/// connection and a refused redial both wait for the hook, and the answer is read between the two.
/// Both have to be told, or the worker keeps believing the answer.
#[test]
fn an_answer_read_between_two_failures_does_not_hide_the_second() {
    in_time(async {
        let tasks = Tasks::new();
        for _ in 0..20 {
            let peer = OkPeer::start("127.0.0.1:0").await;
            let recorder = Recorder::default();
            let (worker, ch, failed_dials) = watched(&recorder, &tasks, &peer).await;
            let reply = arrived_reply(&ch).await;
            let mut stall = recorder.stall_next();
            let busy = reader(reply);
            stall.entered().await;
            let answer = load_poll(&ch).await;
            health_check(&ch).await;

            let before = holders(&ch);
            peer.stop().await;
            until_holders(&ch, before + 1).await;
            let (mut redialing, runtime) = (ch.clone(), tokio::runtime::Handle::current());
            let refused = std::thread::spawn(move || {
                let again = call(&mut redialing, request("/s/m", tonic::body::Body::empty()));
                runtime.block_on(again).is_err()
            });
            let refused_id = refused.thread().id();
            until("the refused dial", || {
                failed_dials.load(Ordering::Acquire) == 1
            })
            .await;

            let mut between = recorder.stall_next();
            drop(stall);
            between.entered().await;
            assert!(failure_pending(&worker));
            read_ok(answer).await;
            liveness::on_contact(&worker);
            assert!(!failure_pending(&worker));
            drop(between);
            busy.join().expect("busy reader");
            assert!(refused.join().expect("refused caller"));
            until("both failures", || recorder.states().len() == 3).await;
            assert_eq!(recorder.states(), [CONNECTED, FAILED, FAILED]);
            assert!(recorder.take_calls().contains(&(FAILED, refused_id)));
            assert!(failure_pending(&worker));
        }
        tasks.stop();
    });
}
