//! `WatchRegime` on a listener: what the leader's stream tells and when,
//! where it ends, and the seats its principals hold.

use super::*;

/// A `WatchRegime` call from `by` for `models` at `interval_ms`.
fn regimes(by: &str, models: &[&str], interval_ms: u32) -> Request<proto::RegimeRequest> {
    from(
        by,
        proto::RegimeRequest {
            models: models.iter().map(|model| (*model).to_owned()).collect(),
            interval_ms,
        },
    )
}

/// A control listener's service on a replica that leads term 1.
fn leading() -> (Elector, Service) {
    let (mut elector, _standing, service) = service_alone(&[Scope::Control]);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    (elector, service)
}

/// The first frames leave at the open, then one tick's frames an
/// interval: the load monitor's where the request names none. A tick that
/// falls due while the reader has not come back is skipped, so a reader
/// that comes back late is told one tick and then waits for the next.
#[tokio::test(start_paused = true)]
async fn a_regime_stream_tells_at_its_open_and_one_tick_an_interval() {
    let (_elector, service) = leading();
    let opened = tokio::time::Instant::now();
    let mut stream = service
        .watch_regime(regimes("operator-a", &["a", "b"], 0))
        .await
        .expect("opened")
        .into_inner();
    let mut tick = async || {
        let mut told = Vec::new();
        for _ in 0..2 {
            let frame = stream.next().await.expect("the stream is open");
            told.push(frame.expect("a frame").model_group);
        }
        (told, opened.elapsed())
    };
    // Each named model answers, in order, though neither holds a worker.
    let (told, at) = tick().await;
    assert_eq!(told, ["a", "b"]);
    assert_eq!(at, Duration::ZERO);
    let (told, at) = tick().await;
    assert_eq!(told, ["a", "b"]);
    assert_eq!(
        at.as_secs(),
        1,
        "the monitor's interval, a second here: {at:?}"
    );
    // Three ticks fall due unread: one is told at once, then the next in
    // its turn.
    tokio::time::advance(Duration::from_millis(3_500)).await;
    let (_, at) = tick().await;
    assert_eq!(at.as_millis() / 100, 45, "{at:?}");
    let (_, at) = tick().await;
    assert_eq!(at.as_millis() / 100, 50, "{at:?}");
}

/// A regime stream hears the role's word from its open on, as a watch
/// does: the word that nobody leads here, told again, ends it `ABORTED`
/// whatever the fence reads. Its seat goes back where the stream is let
/// go.
#[tokio::test]
async fn a_regime_stream_ends_at_the_role_told_after_its_open_and_its_seat_goes_back() {
    let mut elector = Elector::alone(IDENTITY, PATIENT).expect("the settings are in order");
    let (_standing, stood) = watch::channel(ElectionObservation::default());
    let (told, role) = watch::channel(None);
    let (stood, stop, _untold, lag) = bed::unserved(stood);
    let shared = Shared::new(
        ID.to_owned(),
        ADDRESS.to_owned(),
        &elector,
        (stood, stop, role, lag),
        bed::followed(journaled_from(&LeasePlace::Process, 0)),
        (Arc::new(StageRegistry::builtin()), &LeasePlace::Process),
        1,
    )
    .expect("the decider starts");
    let service = Service::new(vec![Scope::Control], Arc::new(shared));
    told.send_replace(None);
    elector.lead_at(Instant::now());
    service.shared.store.set_term(1);
    let open = || service.watch_regime(regimes("operator-a", &["m"], 0));
    let mut held = Vec::new();
    for _ in 0..super::super::watch_regime::STREAMS_MAX {
        held.push(open().await.expect("a seat").into_inner());
    }
    let mut stream = held.pop().expect("the last stream opened");
    let mut next = async || {
        tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("a word within five seconds")
    };
    let frame = next()
        .await
        .expect("the stream is open")
        .expect("a frame: the word before the open ends nothing");
    assert_eq!(
        (frame.model_group.as_str(), frame.regime),
        ("m", proto::OverloadRegime::Saturated as i32)
    );
    told.send_replace(None);
    let ended = next()
        .await
        .expect("the stream's last word")
        .expect_err("the word told after the open");
    assert_eq!(
        (ended.code(), ended.message()),
        (
            Code::Aborted,
            "this replica no longer leads under the WatchRegime stream's term"
        )
    );
    assert!(next().await.is_none(), "the stream is over");
    assert_eq!(service.shared.leading(Instant::now()), Some(1));
    // The ended stream holds its seat until the transport lets it go.
    let refused = open().await.err().expect("four seats are held");
    assert_eq!(refused.code(), Code::ResourceExhausted);
    drop(stream);
    open().await.expect("the seat the ended stream gave back");
}

/// A lead that ends with no word of the role is read at the stream's next
/// tick: the fence says the term is led no more, and the stream ends.
#[tokio::test(start_paused = true)]
async fn a_regime_stream_whose_lead_is_over_ends_at_its_next_tick() {
    let (mut elector, service) = leading();
    let mut stream = service
        .watch_regime(regimes("operator-a", &["m"], 2_000))
        .await
        .expect("opened")
        .into_inner();
    stream
        .next()
        .await
        .expect("the stream is open")
        .expect("the open's frame");
    assert!(elector.release().expect("the lease is let go"));
    let ended = stream
        .next()
        .await
        .expect("the stream's last word")
        .expect_err("the lead is over");
    assert_eq!(ended.code(), Code::Aborted);
    assert!(stream.next().await.is_none());
}

/// A principal's fifth stream is refused by name, and a request refused
/// by a field takes no seat. Another principal's seats are its own.
#[tokio::test]
async fn a_regime_stream_past_its_principals_ceiling_is_refused_by_name() {
    let (_elector, service) = leading();
    let slow = service
        .watch_regime(regimes("operator-a", &[], 60_001))
        .await
        .err()
        .expect("over a minute");
    assert_eq!(slow.code(), Code::InvalidArgument);
    let twice = service
        .watch_regime(regimes("operator-a", &["m", "m"], 0))
        .await
        .err()
        .expect("a model named twice");
    assert_eq!(
        (twice.code(), twice.message()),
        (Code::InvalidArgument, "models: a model id is named once")
    );
    let mut held = Vec::new();
    for _ in 0..super::super::watch_regime::STREAMS_MAX {
        let opened = service.watch_regime(regimes("operator-a", &[], 0)).await;
        held.push(opened.expect("a seat"));
    }
    let refused = service
        .watch_regime(regimes("operator-a", &[], 0))
        .await
        .err()
        .expect("one stream past the ceiling");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this principal holds its ceiling of 4 open WatchRegime streams: end one, then ask again"
        )
    );
    service
        .watch_regime(regimes("operator-b", &[], 0))
        .await
        .expect("another principal's seat");
    // A stream its reader lets go gives its seat back.
    held.pop();
    service
        .watch_regime(regimes("operator-a", &[], 0))
        .await
        .expect("the seat that went back");
}

/// The stream reads the worker objects a registration lays: a worker
/// registered and not yet ready makes its pair, and is not counted.
#[tokio::test]
async fn a_regime_stream_reads_the_workers_the_door_registered() {
    let (_elector, service) = leading();
    let spec = proto::WorkerSpec {
        url: "grpc://10.0.0.5:8000".to_owned(),
        wire: proto::WireMode::Grpc as i32,
        role: proto::Role::Single as i32,
        models: vec!["model-a".to_owned()],
        zone: "east".to_owned(),
        ..Default::default()
    };
    let request = proto::RegisterWorkerRequest {
        spec: Some(spec),
        ..Default::default()
    };
    service
        .register_worker(from("operator-a", request))
        .await
        .expect("registered");
    let mut stream = service
        .watch_regime(regimes("operator-a", &[], 0))
        .await
        .expect("opened")
        .into_inner();
    let frame = stream
        .next()
        .await
        .expect("the stream is open")
        .expect("the open's frame");
    assert_eq!(
        (
            frame.model_group.as_str(),
            frame.zone.as_str(),
            frame.regime,
            frame.healthy_workers
        ),
        (
            "model-a",
            "east",
            proto::OverloadRegime::Saturated as i32,
            0
        )
    );
}
