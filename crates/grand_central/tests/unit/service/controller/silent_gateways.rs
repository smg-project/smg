//! A gateway's session over the controller's own gateway listener, relayed through a socket
//! that can go silent: it then moves no byte either way and closes nothing, as a host that lost
//! power or a network that dropped it.

use std::{
    future::{pending, Future},
    net::SocketAddr,
};

use tokio::{io::copy_bidirectional, task::JoinSet};
use tonic::transport::Endpoint;

use super::{
    oneshot, timeout, valid, watch, Arc, Controller, Duration, Instant, Scope, TcpListener,
    TcpStream,
};
use crate::service::{
    client::{Link, ANSWER_WAIT, KEEPALIVE},
    controller::{gateways::Seen, service::Shared},
};

const GATEWAY: &str = "gateway-a";

/// How often the test reads the gateway table.
const READ_EVERY: Duration = Duration::from_millis(20);

/// Relays each connection to `target` until `silence` turns true. From then it moves no byte,
/// takes no new connection and closes nothing until the returned set is dropped.
async fn relay(target: SocketAddr, silence: watch::Receiver<bool>) -> (SocketAddr, JoinSet<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("its address");
    let mut relay = JoinSet::new();
    relay.spawn(async move {
        let mut carried = JoinSet::new();
        let mut quiet = silence.clone();
        loop {
            let accepted = tokio::select! {
                biased;
                Ok(_) = quiet.wait_for(|silent| *silent) => break,
                accepted = listener.accept() => accepted,
            };
            let Ok((mut near, _)) = accepted else { break };
            let mut silence = silence.clone();
            carried.spawn(async move {
                let Ok(mut far) = TcpStream::connect(target).await else {
                    return;
                };
                tokio::select! {
                    biased;
                    Ok(_) = silence.wait_for(|silent| *silent) => {}
                    _ = copy_bidirectional(&mut near, &mut far) => {}
                }
                pending::<()>().await;
            });
        }
        pending::<()>().await;
    });
    (addr, relay)
}

/// The gateway's one row in the table at `now`.
fn row(shared: &Shared) -> Seen {
    let mut seen = shared.gateways.seen(Instant::now());
    assert_eq!(seen.len(), 1, "one gateway");
    seen.remove(0)
}

/// Serves a controller, links [`GATEWAY`] to its gateway listener through a relay that goes
/// silent at the send of `true`, and runs `case` on the table with the link open.
async fn linked<Case>(case: impl FnOnce(Arc<Shared>, watch::Sender<bool>) -> Case)
where
    Case: Future<Output = ()>,
{
    let mut controller = Controller::bind(valid()).await.expect("the listeners bind");
    let told = controller.identity_as_told("gateway");
    told.expect("the gateway listener takes the told name");
    let shared = Arc::clone(&controller.shared);
    let gateways = controller.listeners.iter();
    let mut gateways = gateways.filter(|bound| bound.scopes.contains(&Scope::Gateway));
    let listener = gateways.next().expect("a gateway listener").addr;
    let (silence, silent) = watch::channel(false);
    let (relayed, _relay) = relay(listener, silent).await;
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = Box::pin(controller.serve(async {
        let _ = stopped.await;
    }));
    let run = async {
        while shared.leading(Instant::now()).is_none() {
            tokio::time::sleep(READ_EVERY).await;
        }
        let endpoint = Endpoint::from_shared(format!("http://{relayed}")).expect("a URI");
        let link = Box::pin(Link::connect(endpoint, GATEWAY))
            .await
            .expect("the link's session opens");
        assert_eq!(row(&shared).gone, None, "the session stands");
        case(Arc::clone(&shared), silence).await;
        drop(link);
        stop.send(()).expect("the serve waits for its stop");
    };
    let (served, ()) = timeout(Duration::from_secs(60), async { tokio::join!(serve, run) })
        .await
        .expect("the serve ends at its stop");
    served.expect("a serve that leaves by its signal");
}

/// The bound is the listener's keepalive: its ping leaves [`KEEPALIVE`] after the last frame it
/// read, the ping's answer is awaited [`ANSWER_WAIT`], 5 s + 5 s, and a second lets the end land.
#[tokio::test]
async fn the_session_of_a_gateway_gone_silent_ends_within_the_keepalive() {
    linked(|shared, silence| async move {
        silence.send(true).expect("the relay hears");
        let ended = async {
            while row(&shared).gone.is_none() {
                tokio::time::sleep(READ_EVERY).await;
            }
        };
        let bound = KEEPALIVE + ANSWER_WAIT + Duration::from_secs(1);
        timeout(bound, ended).await.expect("the session ends");
    })
    .await;
}

/// A quiet gateway that answers the listener's pings keeps its session past two of them.
#[tokio::test]
async fn a_quiet_gateway_that_answers_the_pings_keeps_its_session() {
    linked(|shared, _silence| async move {
        tokio::time::sleep(2 * KEEPALIVE + ANSWER_WAIT).await;
        assert_eq!(row(&shared).gone, None, "the session stands");
    })
    .await;
}
