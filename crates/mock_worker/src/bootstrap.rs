//! HTTP and gRPC prefill workers accept and close bootstrap connections until shutdown.
//! That suffices for the gateway's health probe. TokenSpeed encode workers also handle
//! prefill rendezvous.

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

const MAX_ENCODE_ROOMS: usize = 4096;

/// A stalled or failed encoder must not block mock prefill indefinitely.
const ENCODE_RENDEZVOUS_TIMEOUT: Duration = Duration::from_secs(30);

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
    pub(crate) fn new() -> Self {
        Self::default()
    }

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

    pub(crate) async fn wait(&self, room: i64) {
        loop {
            let notified = self.notify.notified();
            // Register before checking the room to avoid missing a concurrent `record` wakeup.
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.contains(room) {
                return;
            }
            notified.await;
        }
    }
}

/// Bind any advertised port before registration and serving so it is up when health answers.
/// No port yields `None`. A bind error names the port and stops the worker.
pub(crate) async fn bind(host: &str, port: Option<u16>) -> Result<Option<TcpListener>, String> {
    let Some(port) = port else {
        return Ok(None);
    };
    TcpListener::bind((host, port))
        .await
        .map(Some)
        .map_err(|e| format!("bootstrap port bind {host}:{port} failed: {e}"))
}

/// A caller-supplied listener must match the configured bootstrap port.
/// A mismatch or no advertised port stops the worker just like a bind failure.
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
                    // Descriptor exhaustion can fail every accept immediately. Avoid spinning.
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            },
            // Keep the watch guard inside the future so it cannot span other awaits.
            () = async {
                let _ = stopped.wait_for(|stop| *stop).await;
            } => break,
        }
    }
}

/// Probes that disconnect without a header close immediately. A prefill sending
/// `ENCODE_RENDEZVOUS_MAGIC` plus a room waits for the encoder to record that room.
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
    // Send `W` before waiting so tests can distinguish this server from `accept_and_close`.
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

/// To support synthetic test ports, allow prefill on connect, header write or ack read
/// errors, or an ack other than `W`. After `W`, require `K`. Both the ack timeout and
/// the overall timeout return errors.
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
