//! The bootstrap port a prefill or encode worker binds, on either wire: where
//! a partner's engine would rendezvous for the handoff. Prefill workers accept
//! and close each connection (which is all the gateway's health probe asks),
//! while TokenSpeed encode workers also serve mock prefill rendezvous
//! handshakes (`ENCODE_RENDEZVOUS_MAGIC` + `room`) until the worker stops.

use std::{
    collections::{HashSet, VecDeque},
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{watch, Notify},
    task::JoinSet,
};

/// Maximum number of encode rendezvous rooms retained in memory per encode worker.
const MAX_ENCODE_ROOMS: usize = 4096;

/// Bounded wait for an encode worker to complete a `bootstrap_room` so a
/// failed or stalled encoder cannot hang mock prefill indefinitely.
const ENCODE_RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

/// Wire magic identifying a mock prefill worker awaiting an encode rendezvous.
const ENCODE_RENDEZVOUS_MAGIC: &[u8; 16] = b"SMG_MOCK_ENC_V1\0";

#[derive(Default)]
struct EncodeRoomQueue {
    order: VecDeque<i64>,
    set: HashSet<i64>,
}

/// Bounded registry of TokenSpeed encode rendezvous rooms completed by an encode worker.
#[derive(Default)]
pub(crate) struct EncodeRooms {
    rooms: Mutex<EncodeRoomQueue>,
    notify: Notify,
}

impl EncodeRooms {
    /// Create an empty encode room registry.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Record a completed `bootstrap_room` and wake any waiting prefill handshake.
    pub(crate) fn record(&self, room: i64) {
        if room == 0 {
            return;
        }
        {
            let mut guard = self.rooms.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.set.insert(room) {
                if guard.order.len() >= MAX_ENCODE_ROOMS {
                    if let Some(oldest) = guard.order.pop_front() {
                        guard.set.remove(&oldest);
                    }
                }
                guard.order.push_back(room);
            }
        }
        self.notify.notify_waiters();
    }

    fn contains(&self, room: i64) -> bool {
        self.rooms
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .set
            .contains(&room)
    }

    /// Wait until `room` has been recorded by the encode worker.
    pub(crate) async fn wait(&self, room: i64) {
        loop {
            let notified = self.notify.notified();
            // Register as a waiter before checking `contains` so a concurrent
            // `record` + `notify_waiters` cannot slip in between and miss us.
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.contains(room) {
                return;
            }
            notified.await;
        }
    }
}

/// Bind `port` on `host` for the worker that advertises it, before the worker
/// serves, as an engine's bootstrap server is up when its health answers.
/// `None` for a worker that binds no port; an error names a port that could
/// not be bound, which stops the worker as its own port would.
pub(crate) async fn bind(host: &str, port: Option<u16>) -> Result<Option<TcpListener>, String> {
    let Some(port) = port else {
        return Ok(None);
    };
    TcpListener::bind((host, port))
        .await
        .map(Some)
        .map_err(|e| format!("bootstrap port bind {host}:{port} failed: {e}"))
}

/// The listener a worker's caller bound for it, held to the `port` the worker
/// advertises: the configuration says the port once, so a listener on any
/// other port, or one handed to a worker that advertises none, is an error,
/// which stops the worker as a port that could not be bound does.
pub(crate) fn handed(
    listener: TcpListener,
    port: Option<u16>,
) -> Result<Option<TcpListener>, String> {
    let bound = listener.local_addr().ok().map(|addr| addr.port());
    if bound.is_some() && bound == port {
        Ok(Some(listener))
    } else {
        Err(format!(
            "bootstrap listener stands on port {bound:?}, the worker advertises {port:?}"
        ))
    }
}

/// Accept and close every connection to the bootstrap port until the worker
/// stops.
pub(crate) async fn accept_and_close(listener: TcpListener, mut stopped: watch::Receiver<bool>) {
    loop {
        tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((connection, _)) => drop(connection),
                Err(e) => {
                    tracing::warn!(
                        "bootstrap port {:?}: accept failed: {e}",
                        listener.local_addr().ok()
                    );
                    // A listener out of descriptors would fail every accept
                    // at once; a pause keeps the loop from spinning on it.
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
            // The wait's guard stays inside its own future: a select arm
            // that yielded it would hold it across the loop's awaits.
            () = async {
                let _ = stopped.wait_for(|stop| *stop).await;
            } => break,
        }
    }
}

/// Serve the encode worker's bootstrap port: TCP health probes that disconnect
/// without sending the mock rendezvous header are closed immediately, while mock
/// prefill workers sending `ENCODE_RENDEZVOUS_MAGIC` + `room` wait until
/// `rooms` records that room.
pub(crate) async fn serve_encode_bootstrap(
    listener: TcpListener,
    rooms: Arc<EncodeRooms>,
    mut stopped: watch::Receiver<bool>,
) {
    let mut tasks = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((conn, _)) => {
                    let rooms = Arc::clone(&rooms);
                    let conn_stopped = stopped.clone();
                    tasks.spawn(handle_encode_bootstrap_conn(conn, rooms, conn_stopped));
                }
                Err(e) => {
                    tracing::warn!(
                        "bootstrap port {:?}: accept failed: {e}",
                        listener.local_addr().ok()
                    );
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
            Some(_) = tasks.join_next(), if !tasks.is_empty() => {}
            () = async {
                let _ = stopped.wait_for(|stop| *stop).await;
            } => break,
        }
    }
}

async fn handle_encode_bootstrap_conn(
    mut conn: TcpStream,
    rooms: Arc<EncodeRooms>,
    mut stopped: watch::Receiver<bool>,
) {
    let mut header = [0u8; 24];
    let read = tokio::time::timeout(Duration::from_secs(2), conn.read_exact(&mut header)).await;
    let Ok(Ok(_)) = read else {
        return;
    };
    if &header[..16] != ENCODE_RENDEZVOUS_MAGIC {
        return;
    }
    let room = i64::from_le_bytes(header[16..24].try_into().unwrap_or([0u8; 8]));
    // Acknowledge that this listener is a mock encode bootstrap server before waiting,
    // distinguishing it from an `accept_and_close` listener in unit tests.
    if conn.write_all(b"W").await.is_err() {
        return;
    }
    let mut eof = [0u8; 1];
    tokio::select! {
        () = rooms.wait(room) => {
            let _ = conn.write_all(b"K").await;
        }
        _ = conn.read(&mut eof) => {}
        () = async {
            let _ = stopped.wait_for(|stop| *stop).await;
        } => {}
    }
}

/// Wait for `room` on a mock encode worker's bootstrap port. Returns `Ok(())`
/// immediately if no encode bootstrap server is listening (e.g. unit tests with
/// synthetic ports), and errors if a live encode server closes or times out
/// before delivering.
pub(crate) async fn await_encode_room(host: &str, port: u16, room: i64) -> Result<(), String> {
    tokio::time::timeout(ENCODE_RENDEZVOUS_TIMEOUT, async {
        let Ok(mut conn) = TcpStream::connect((host, port)).await else {
            return Ok(());
        };
        let mut header = [0u8; 24];
        header[..16].copy_from_slice(ENCODE_RENDEZVOUS_MAGIC);
        header[16..24].copy_from_slice(&room.to_le_bytes());
        if conn.write_all(&header).await.is_err() {
            return Ok(());
        }
        let mut ack = [0u8; 1];
        let Ok(ack_read) =
            tokio::time::timeout(Duration::from_secs(2), conn.read_exact(&mut ack)).await
        else {
            return Err(format!(
                "mock-worker: encode bootstrap ack timed out for room {room}"
            ));
        };
        if ack_read.is_err() || ack[0] != b'W' {
            return Ok(());
        }
        let mut done = [0u8; 1];
        match conn.read_exact(&mut done).await {
            Ok(_) if done[0] == b'K' => Ok(()),
            _ => Err(
                "mock-worker: encode bootstrap connection closed before room arrived".to_string(),
            ),
        }
    })
    .await
    .unwrap_or_else(|_| {
        Err(format!(
            "mock-worker: timed out waiting for encode bootstrap room {room}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn client_disconnect_cleans_up_bootstrap_handler_before_room_arrives() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind bootstrap listener");
        let addr = listener.local_addr().expect("listener addr");
        let rooms = Arc::new(EncodeRooms::new());
        let (_stop, stopped) = watch::channel(false);

        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            let (conn, _) = listener.accept().await.expect("accept client");
            handle_encode_bootstrap_conn(conn, rooms, stopped).await;
        });

        let mut client = TcpStream::connect(addr)
            .await
            .expect("connect to bootstrap");
        let mut header = [0u8; 24];
        header[..16].copy_from_slice(ENCODE_RENDEZVOUS_MAGIC);
        header[16..24].copy_from_slice(&42_i64.to_le_bytes());
        client.write_all(&header).await.expect("write header");

        let mut ack = [0u8; 1];
        client.read_exact(&mut ack).await.expect("read W ack");
        assert_eq!(ack[0], b'W');

        // Drop the client without waiting for room 42 or triggering shutdown.
        drop(client);

        let joined = tokio::time::timeout(Duration::from_secs(2), tasks.join_next())
            .await
            .expect("bootstrap handler exits promptly when peer disconnects")
            .expect("bootstrap task present");
        joined.expect("bootstrap handler task completes cleanly");
    }

    #[test]
    fn a_full_room_registry_forgets_its_oldest_room() {
        let rooms = EncodeRooms::new();
        let last = i64::try_from(MAX_ENCODE_ROOMS).expect("bound fits") + 1;
        for room in 1..=last {
            rooms.record(room);
        }
        assert!(!rooms.contains(1), "the oldest room is forgotten");
        assert!(rooms.contains(2));
        assert!(rooms.contains(last));
    }

    #[test]
    fn room_zero_is_never_recorded() {
        let rooms = EncodeRooms::new();
        rooms.record(0);
        assert!(!rooms.contains(0));
    }

    #[tokio::test]
    async fn a_header_without_the_rendezvous_magic_is_closed_unanswered() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind bootstrap listener");
        let addr = listener.local_addr().expect("listener addr");
        let rooms = Arc::new(EncodeRooms::new());
        let (_stop, stopped) = watch::channel(false);
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            let (conn, _) = listener.accept().await.expect("accept client");
            handle_encode_bootstrap_conn(conn, rooms, stopped).await;
        });

        let mut client = TcpStream::connect(addr)
            .await
            .expect("connect to bootstrap");
        let mut header = [0u8; 24];
        header[..16].copy_from_slice(b"NOT_THE_MAGIC_V1");
        header[16..24].copy_from_slice(&42_i64.to_le_bytes());
        client.write_all(&header).await.expect("write header");

        let mut answer = Vec::new();
        tokio::time::timeout(Duration::from_secs(2), client.read_to_end(&mut answer))
            .await
            .expect("the handler closes a connection with a foreign header")
            .expect("read to the end");
        assert!(answer.is_empty(), "{answer:?}");
        let joined = tasks.join_next().await.expect("bootstrap task present");
        joined.expect("bootstrap handler ends");
    }

    #[tokio::test]
    async fn a_port_that_only_accepts_and_closes_lets_the_prefill_go_on() {
        let listener = TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind bootstrap listener");
        let port = listener.local_addr().expect("listener addr").port();
        let (stop, stopped) = watch::channel(false);
        let mut tasks = JoinSet::new();
        tasks.spawn(accept_and_close(listener, stopped));

        assert_eq!(await_encode_room("127.0.0.1", port, 42).await, Ok(()));

        stop.send(true).expect("stop the bootstrap server");
        let joined = tasks.join_next().await.expect("bootstrap task present");
        joined.expect("bootstrap server ends");
    }
}
