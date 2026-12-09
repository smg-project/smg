//! A request that waits in a hold while its controller's list of workers
//! is unproven. A controller that starts, or starts again in place, leads
//! a list that nobody has proven until its rows have settled. Until then
//! it refuses no request for want of a worker, since that worker may
//! still register: the gateway keeps a held request waiting, and the
//! request is served once its worker has registered.

use super::*;

/// A spec whose admission holds every band up to zero behind a load limit
/// of four sends a worker. A ticket waits thirty seconds at the longest,
/// far longer than a case here takes.
const HOLDS_LONG: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "admissions":{"batch":{
        "load_limits":{"single":[{"limit":4,"metrics":[{"name":"sent.requests"}]}]},
        "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
            "queues":[{"priority":{"max":0},"size":4,"timeout_ms":30000}]}}},
    "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;

/// Runs `step` to its end while the held request `held` is polled beside
/// it, and panics where the request is answered first: it is to wait.
async fn while_it_waits<S: std::future::Future>(
    held: &mut (impl std::future::Future<Output = StatusCode> + Unpin),
    step: S,
) -> S::Output {
    let step = std::pin::pin!(step);
    match select(step, held).await {
        Either::Left((done, _)) => done,
        Either::Right((status, _)) => panic!("the held request is answered {status}"),
    }
}

/// A held request waits for a worker that its controller was not told
/// yet, while the controller's list is unproven. The gateway stands as it
/// stands right behind its controller's restart: it holds a worker of the
/// model, and the controller's list holds none. The controller leads its
/// first list over no row, so that list is unproven, and the gateway's
/// watch asks for the list whole, so no watch is held for it.
///
/// The request's ask finds no worker at the controller. A shed there
/// would be the request's answer, a 503. The controller answers `Busy`
/// instead, and the gateway keeps the request on a ticket of its own: it
/// waits past two of its asks, and the gateway's own worker is sent
/// nothing. The worker then registers at the controller. The request's
/// next ask is placed on it, and that worker answers the request.
#[tokio::test]
async fn a_held_request_waits_for_a_worker_its_unproven_controller_was_not_told_yet() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), HOLDS_LONG).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);
        until("the session with the controller", || link(&app).stands()).await;
        let spec: PolicySpec = serde_json::from_str(HOLDS_LONG).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", taken).await;
        let (kept_url, kept) = counting_worker().await;
        hold_here(&app, &kept_url);
        let router = Router::new(&app).await.expect("the HTTP router");

        // No worker of the model stands at the controller, and one may
        // still register: the request waits, past two of its asks.
        let mut held = Box::pin(generate(&router));
        let past_two_asks = Duration::from_millis(2_300);
        while_it_waits(&mut held, tokio::time::sleep(past_two_asks)).await;
        let reached = kept.load(Ordering::SeqCst);
        assert_eq!(reached, 0, "a held request is sent nowhere");

        // The worker registers at the controller, and the request's next
        // ask is placed on it.
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let answered = tokio::time::timeout(WITHIN, &mut held).await;
        let by_its_worker = Some(StatusCode::OK);
        assert_eq!(answered.ok(), by_its_worker, "its worker registered");
        let reached = (sent.load(Ordering::SeqCst), kept.load(Ordering::SeqCst));
        assert_eq!(reached, (1, 0), "the worker its controller named");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
