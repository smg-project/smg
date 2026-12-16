// Ported from the Apache-2.0 reference `vllm-engine-core-client`
// (vllm-project/vllm): transport.rs.
//
// The frontend (SMG) BINDS all sockets; engines CONNECT in. Scoped to a single
// shared transport with no DP coordinator (coordinator lands with DP>1). The
// reference's `expect`/`panic`/`hex`/`thiserror-ext`/`enum-as-inner` are
// replaced with std/error-handled equivalents to satisfy `clippy -D warnings`.

//! The ZMQ transport: the sockets the frontend binds, the handshake that admits each engine, the
//! sends to one engine and the output loop that reads them all.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Debug,
    ops::Deref,
};

use bytes::Bytes;
use futures::channel::mpsc::Receiver as SocketEvents;
use tokio::{sync::mpsc, time::Instant};
use tracing::{debug, error, info, trace, warn};
use zeromq::{
    prelude::{Socket, SocketRecv, SocketSend},
    util::PeerIdentity,
    PullSocket, RouterRecvHalf, RouterSendHalf, RouterSocket, SocketEvent, ZmqError, ZmqMessage,
};

use crate::{
    codec::{decode_msgpack, encode_msgpack},
    error::{Error, Result},
    protocol::{
        handshake::{
            EngineCoreReadyResponse, HandshakeAddresses, HandshakeInitMessage, ReadyMessage,
        },
        EngineBatch, EngineProtocol,
    },
    startup::{StartupBudget, StartupClock},
};

/// Single-frame sentinel Python `EngineCoreProc` emits on the output socket when
/// the engine dies.
pub const ENGINE_CORE_DEAD_SENTINEL: &[u8] = b"ENGINE_CORE_DEAD";

/// Opaque routing identity of one engine on the frontend transport.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EngineId(Bytes);

impl Debug for EngineId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EngineId(")?;
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        write!(f, ")")
    }
}

impl EngineId {
    /// The engine id as a ZMQ frame.
    pub fn to_frame(&self) -> Bytes {
        self.0.clone()
    }

    /// Consume into the underlying ZMQ frame.
    pub fn into_frame(self) -> Bytes {
        self.0
    }

    /// Parse the Python-compatible engine index (two-byte little-endian ROUTER
    /// identity used by `EngineCoreProc`), or `None` if not two bytes.
    pub fn engine_index(&self) -> Option<u32> {
        if self.len() != 2 {
            return None;
        }
        Some(u16::from_le_bytes([self[0], self[1]]) as u32)
    }

    /// Construct an engine id from the Python-compatible engine index encoding.
    /// The identity is two bytes, so an index above [`u16::MAX`] cannot be
    /// represented — it would alias another rank's identity.
    pub fn from_engine_index(value: u32) -> Self {
        debug_assert!(
            value <= u32::from(u16::MAX),
            "engine index {value} does not fit the 2-byte engine identity"
        );
        Self(Bytes::copy_from_slice(&(value as u16).to_le_bytes()))
    }
}

impl Deref for EngineId {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.0.as_ref()
    }
}

impl From<Vec<u8>> for EngineId {
    fn from(value: Vec<u8>) -> Self {
        Self(Bytes::from(value))
    }
}

impl<const N: usize> From<&[u8; N]> for EngineId {
    fn from(value: &[u8; N]) -> Self {
        Self(Bytes::copy_from_slice(value))
    }
}

impl TryFrom<EngineId> for PeerIdentity {
    type Error = ZmqError;

    fn try_from(value: EngineId) -> std::result::Result<Self, Self::Error> {
        PeerIdentity::try_from(value.into_frame())
    }
}

/// Per-engine handshake result collected while bootstrapping one shared
/// transport.
#[derive(Clone, Debug)]
pub struct ConnectedEngine {
    /// The identity of the connected engine.
    pub engine_id: EngineId,
    /// Post-init configuration received on the input socket registration.
    pub ready_response: EngineCoreReadyResponse,
}

/// The connected shared transport plus all registered engines after a
/// successful startup handshake.
pub struct ConnectedTransport {
    /// Local address of the shared input socket engines connect to for requests.
    pub input_address: String,
    /// Local address of the shared output socket engines connect to for outputs.
    pub output_address: String,
    /// All engines connected through the startup handshake.
    pub engines: Vec<ConnectedEngine>,
    /// The sending half of the shared input ROUTER socket.
    pub input_send: RouterSendHalf,
    /// Reports asynchronous disconnects after local send admission.
    pub input_events: SocketEvents<SocketEvent>,
    /// Drives read-side disconnect detection after the registration handshake.
    pub input_recv: RouterRecvHalf,
    /// The shared output PULL socket for receiving all engines' responses.
    pub output_socket: PullSocket,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum EngineStartupState {
    HelloReceived,
    ReadyReceived,
}

#[cfg(test)]
thread_local! {
    /// The startup states of engines this thread read: the work a unit test
    /// counts, with the harness running each test on a thread of its own.
    static STARTUP_STATES_READ: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Pause the next send on a current-thread test runtime until the test releases it.
    pub(crate) static SEND_GATE: std::cell::Cell<Option<std::sync::Arc<tokio::sync::Barrier>>> =
        const { std::cell::Cell::new(None) };
}

/// The startup states this thread read so far.
#[cfg(test)]
fn startup_states_read() -> usize {
    STARTUP_STATES_READ.with(std::cell::Cell::get)
}

impl EngineStartupState {
    fn is_ready_received(&self) -> bool {
        #[cfg(test)]
        STARTUP_STATES_READ.with(|count| count.set(count.get() + 1));
        matches!(self, Self::ReadyReceived)
    }
}

fn unexpected_handshake(message: impl Into<String>) -> Error {
    Error::UnexpectedHandshakeMessage {
        message: message.into(),
    }
}

/// How many engines a handshake awaits on its sockets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineCount {
    /// This many, as the caller was told.
    Exactly(usize),
    /// As many as the first engine to speak declares in its HELLO (or READY)
    /// `engine_count`: an attention-DP group says its size, so a frontend
    /// that was not told the count awaits the whole group. An engine that
    /// declares none dials alone.
    Declared,
}

impl From<usize> for EngineCount {
    fn from(count: usize) -> Self {
        Self::Exactly(count)
    }
}

/// Engine count and optional leader-owned values delivered to every engine in
/// `INIT`.
#[derive(Debug, Clone, PartialEq)]
pub struct HandshakeConfig {
    /// How many engines the handshake awaits.
    pub engine_count: EngineCount,
    /// Leader-owned `ParallelConfig` fields shared with every rank in `INIT`
    /// (empty for same-host or independent-DP launches).
    pub parallel_config: BTreeMap<String, crate::codec::OpaqueValue>,
}

impl<T: Into<EngineCount>> From<T> for HandshakeConfig {
    fn from(count: T) -> Self {
        Self {
            engine_count: count.into(),
            parallel_config: BTreeMap::new(),
        }
    }
}

/// The count a handshake message settles: a declared `engine_count`, or one
/// engine for an engine that declares none.
fn declared_count(message: &ReadyMessage) -> usize {
    message.engine_count.unwrap_or(1).max(1)
}

/// Connect to one or more engines through the startup handshake protocol,
/// returning the shared data-plane transport plus the registered engines.
///
/// The frontend binds the shared input/output sockets first, then the handshake
/// socket, drives HELLO -> INIT -> READY per engine, and finally waits for each
/// engine to register (its `EngineCoreReadyResponse`) on the input socket.
///
/// `config` carries how many engines to await ([`EngineCount`]; a plain count
/// is [`EngineCount::Exactly`]) and any leader-owned `parallel_config` values
/// to send in `INIT`. `startup` bounds the waits: a plain
/// [`std::time::Duration`] is a per-message timeout; a [`StartupBudget`] lets
/// signs of life from outside the wire extend the silence bound, under a
/// ceiling.
pub async fn connect_handshake(
    handshake_address: &str,
    config: impl Into<HandshakeConfig>,
    local_input_address: &str,
    local_output_address: &str,
    startup: impl Into<StartupBudget>,
) -> Result<ConnectedTransport> {
    // Settled up front when the caller says it, else by the first engine to
    // speak.
    let config = config.into();
    let mut expected = match config.engine_count {
        EngineCount::Exactly(0) => {
            return Err(unexpected_handshake("expected engine_count >= 1"));
        }
        EngineCount::Exactly(count) => Some(count),
        EngineCount::Declared => None,
    };
    let clock = StartupClock::new(startup);

    info!(
        engine_count = ?expected,
        handshake_address, "waiting for engines to connect"
    );

    // 1. Bind shared input/output sockets first so every engine receives the
    //    same data-plane addresses during handshake.
    let (input_address, mut input_socket, output_address, output_socket) =
        bind_local_sockets(local_input_address, local_output_address).await?;
    let input_events = input_socket.monitor();
    info!(%input_address, %output_address, "bound local transport sockets");

    // Pre-encode INIT once so every rank (and any restarted rank sending a
    // second HELLO) receives the exact same addresses and parallel_config map.
    let init_message = HandshakeInitMessage {
        addresses: HandshakeAddresses {
            inputs: vec![input_address.to_string()],
            outputs: vec![output_address.to_string()],
            coordinator_input: None,
            coordinator_output: None,
            frontend_stats_publish_address: None,
        },
        parallel_config: config.parallel_config,
    };
    let payload = Bytes::from(encode_msgpack(&init_message)?);

    // 2. Bind the shared handshake socket. All engines connect here with their
    //    own identities; startup order does not matter.
    let mut handshake_socket = RouterSocket::new();
    handshake_socket.bind(handshake_address).await?;

    let mut engines: BTreeMap<EngineId, EngineStartupState> = BTreeMap::new();
    // How many greeted engines still owe their READY. The loop asks at every
    // message whether one is left; a count answers that without a walk of
    // every engine's state.
    let mut ready_owed = 0_usize;

    // 3. Drive HELLO -> INIT -> READY for every engine in one loop, until
    //    every engine has said both. READY may overlap the HELLO phase, so a
    //    HELLO is answered with INIT while engines are still missing and
    //    refused once all are known, and a READY marks its engine whenever
    //    it arrives.
    //
    //    An engine says HELLO once when it starts and READY once when its
    //    init is done, and repeats neither; the frontend that answered its
    //    HELLO need not be the one that hears its READY, when the frontend
    //    restarted or bound again while the engine was loading. So a READY
    //    from an engine no HELLO of this handshake introduced is taken as
    //    that engine's (the INIT it holds names these same addresses), and a
    //    second HELLO from an engine still between INIT and READY is a
    //    restarted engine process, greeted again. Either way the engine
    //    registers on the input socket once ready, as every engine does.
    while expected.is_none_or(|count| engines.len() < count) || ready_owed > 0 {
        let awaiting_hello = expected.is_none_or(|count| engines.len() < count);
        let stage = if awaiting_hello { "HELLO" } else { "READY" };
        let message = clock.wait(stage, handshake_socket.recv()).await??;
        let (engine_id, handshake_message) = decode_handshake_message(message)?;
        let declared = declared_count(&handshake_message);
        let engine_count = match expected {
            Some(count) => {
                if handshake_message.engine_count.is_some() && declared != count {
                    warn!(
                        ?engine_id,
                        declared,
                        expected = count,
                        "engine declares a group of a different size than this handshake awaits"
                    );
                }
                count
            }
            None => {
                info!(
                    ?engine_id,
                    engine_count = declared,
                    "awaiting the engine group it declares"
                );
                *expected.insert(declared)
            }
        };
        match handshake_message.status.as_deref() {
            Some("HELLO") => match engines.get(&engine_id) {
                None if awaiting_hello => {
                    debug!(?engine_id, "received HELLO from engine");
                    send_init_message(&mut handshake_socket, &engine_id, &payload, &clock).await?;
                    engines.insert(engine_id, EngineStartupState::HelloReceived);
                    ready_owed += 1;
                }
                None => {
                    return Err(unexpected_handshake(format!(
                        "duplicate HELLO for engine id {engine_id:?} after INIT phase: every one \
                         of the {engine_count} expected engine(s) is known"
                    )));
                }
                Some(EngineStartupState::HelloReceived) => {
                    info!(
                        ?engine_id,
                        "received a second HELLO from an engine between INIT and READY: its \
                         process restarted while it was loading; greeting it again"
                    );
                    send_init_message(&mut handshake_socket, &engine_id, &payload, &clock).await?;
                }
                Some(EngineStartupState::ReadyReceived) => {
                    return Err(unexpected_handshake(format!(
                        "duplicate HELLO for engine id {engine_id:?} after its READY"
                    )));
                }
            },
            Some("READY") => match engines.get_mut(&engine_id) {
                Some(state) if !state.is_ready_received() => {
                    debug!(?engine_id, "received READY from engine");
                    *state = EngineStartupState::ReadyReceived;
                    ready_owed -= 1;
                }
                Some(_) => {
                    return Err(unexpected_handshake(format!(
                        "duplicate READY for engine id {engine_id:?}"
                    )));
                }
                None if awaiting_hello => {
                    warn!(
                        ?engine_id,
                        "received READY from an engine this handshake never greeted: an earlier \
                         handshake of this frontend answered its HELLO with these same addresses \
                         while it was loading; taking it as ready"
                    );
                    engines.insert(engine_id, EngineStartupState::ReadyReceived);
                }
                None => {
                    return Err(unexpected_handshake(format!(
                        "READY for unexpected engine id {engine_id:?}: every one of the \
                         {engine_count} expected engine(s) is known"
                    )));
                }
            },
            other => {
                return Err(unexpected_handshake(format!(
                    "unexpected handshake status {other:?}"
                )))
            }
        }
    }

    // 4. Wait for every engine to register on the shared input socket.
    let engines =
        wait_for_input_registrations(&mut input_socket, engines.into_keys(), &clock).await?;
    info!(engine_count = engines.len(), "engines connected");

    let (input_send, input_recv) = input_socket.split();

    Ok(ConnectedTransport {
        input_address,
        output_address,
        engines,
        input_send,
        input_events,
        input_recv,
        output_socket,
    })
}

/// Bind the shared input (ROUTER) and output (PULL) sockets to the given
/// addresses (`ipc://` on the same host, `tcp://` otherwise).
async fn bind_local_sockets(
    local_input_address: &str,
    local_output_address: &str,
) -> Result<(String, RouterSocket, String, PullSocket)> {
    let mut input_socket = RouterSocket::new();
    let input_address = input_socket.bind(local_input_address).await?.to_string();

    let mut output_socket = PullSocket::new();
    let output_address = output_socket.bind(local_output_address).await?.to_string();

    Ok((input_address, input_socket, output_address, output_socket))
}

/// Decode a 2-frame handshake message `[engine_id, ready-payload]`.
fn decode_handshake_message(message: ZmqMessage) -> Result<(EngineId, ReadyMessage)> {
    let frames = message.into_vec();
    let [id_frame, payload] = frames.as_slice() else {
        return Err(unexpected_handshake(format!(
            "expected 2 frames, got {}",
            frames.len()
        )));
    };
    let engine_id = EngineId(id_frame.clone());
    let handshake_message: ReadyMessage = decode_msgpack(payload)?;
    Ok((engine_id, handshake_message))
}

/// Send a pre-encoded INIT payload giving the engine the frontend's data-plane
/// addresses and leader-owned `parallel_config`. The send waits under `clock`,
/// as the handshake's receives do: a send that cannot end fails the handshake
/// at its startup bound.
async fn send_init_message(
    handshake_socket: &mut impl SocketSend,
    engine_id: &EngineId,
    payload: &Bytes,
    clock: &StartupClock,
) -> Result<()> {
    let mut message = ZmqMessage::from(engine_id.to_frame());
    message.push_back(payload.clone());
    clock
        .wait("INIT send", handshake_socket.send(message))
        .await??;
    debug!(?engine_id, "sent INIT to engine");
    Ok(())
}

/// Wait for each engine to connect to the shared input socket and register with
/// `[identity, EngineCoreReadyResponse]`.
async fn wait_for_input_registrations(
    input_socket: &mut RouterSocket,
    expected_engines: impl IntoIterator<Item = EngineId>,
    clock: &StartupClock,
) -> Result<Vec<ConnectedEngine>> {
    let expected_engines = expected_engines.into_iter().collect::<Vec<_>>();
    let mut pending = expected_engines.iter().cloned().collect::<BTreeSet<_>>();
    let mut ready_responses = BTreeMap::new();

    while !pending.is_empty() {
        let registration = clock
            .wait("input registration", input_socket.recv())
            .await
            .map_err(|error| match error {
                Error::HandshakeTimeout { timeout, .. } => {
                    Error::InputRegistrationTimeout { timeout }
                }
                other => other,
            })??;

        let frames = registration.into_vec();
        let [id_frame, payload] = frames.as_slice() else {
            return Err(unexpected_handshake(format!(
                "expected 2 frames for engine input registration, got {}",
                frames.len()
            )));
        };
        let engine_id = EngineId(id_frame.clone());
        if !pending.remove(&engine_id) {
            return Err(unexpected_handshake(format!(
                "input registration for unexpected engine id {engine_id:?}"
            )));
        }
        if payload.is_empty() {
            return Err(unexpected_handshake(format!(
                "empty EngineCoreReadyResponse from engine id {engine_id:?}"
            )));
        }
        let ready_response: EngineCoreReadyResponse = decode_msgpack(payload)?;
        debug!(?engine_id, "received input registration from engine");
        ready_responses.insert(engine_id, ready_response);
    }

    expected_engines
        .into_iter()
        .map(|engine_id| {
            let ready_response = ready_responses.remove(&engine_id).ok_or_else(|| {
                unexpected_handshake(format!(
                    "missing ready response for engine id {engine_id:?}"
                ))
            })?;
            Ok(ConnectedEngine {
                engine_id,
                ready_response,
            })
        })
        .collect()
}

/// Check every connected engine's declared positional layouts against the
/// prefixes `P`'s encoders fill ([`EngineProtocol::check_layouts`]), once,
/// before the first request goes out: a mismatch fails the connection with
/// the engine, the struct and the field named, rather than failing each
/// request that engine cannot decode.
pub fn check_engine_layouts<P: EngineProtocol>(transport: &ConnectedTransport) -> Result<()> {
    for engine in &transport.engines {
        if let Err(error) = P::check_layouts(&engine.ready_response) {
            let engine_id = &engine.engine_id;
            return Err(match error {
                Error::WireLayoutMismatch { message } => Error::WireLayoutMismatch {
                    message: format!("engine {engine_id:?}: {message}"),
                },
                other => other,
            });
        }
    }
    Ok(())
}

/// Send an encoded request to one engine over the shared input ROUTER socket.
/// Frames: `[engine_id, request_type, payload, aux..]`.
pub async fn send_message(
    input_send: &mut RouterSendHalf,
    engine_id: &EngineId,
    request_type: Bytes,
    payload: Bytes,
    aux_frames: Vec<Bytes>,
) -> Result<()> {
    let mut message = ZmqMessage::from(engine_id.to_frame());
    message.push_back(request_type);
    message.push_back(payload);
    for frame in aux_frames {
        message.push_back(frame);
    }
    trace!(
        ?engine_id,
        frame_count = message.len(),
        "sending ZMQ message"
    );
    #[cfg(test)]
    if let Some(gate) = SEND_GATE.take() {
        gate.wait().await;
        gate.wait().await;
    }
    input_send.send(message).await?;
    Ok(())
}

/// Receive engine outputs from the shared PULL socket, decode them with the
/// engine's protocol `P`, and forward them on `tx`. Terminates on the
/// `ENGINE_CORE_DEAD` sentinel, a transport error, or when the receiver is
/// dropped. Decode errors are forwarded but do not stop the loop.
pub async fn run_output_loop<P: EngineProtocol>(
    output_socket: PullSocket,
    tx: mpsc::Sender<Result<EngineBatch<P::Output>>>,
    layout: P::Layout,
) {
    run_output_loop_with::<P, _>(output_socket, layout, |_, item| {
        let tx = tx.clone();
        async move { tx.send(item).await.is_ok() }
    })
    .await;
}

/// Same as [`run_output_loop`], stamping each received batch with the instant
/// it was read from zeromq so the dispatcher can tell whether an idle snapshot
/// arrived before or after a local abort was admitted by the input writer.
pub(crate) async fn run_output_loop_stamped<P: EngineProtocol>(
    output_socket: PullSocket,
    tx: mpsc::Sender<(Instant, Result<EngineBatch<P::Output>>)>,
    layout: P::Layout,
) {
    run_output_loop_with::<P, _>(output_socket, layout, |received_at, item| {
        let tx = tx.clone();
        async move { tx.send((received_at, item)).await.is_ok() }
    })
    .await;
}

async fn run_output_loop_with<P, F>(
    mut output_socket: PullSocket,
    layout: P::Layout,
    mut forward: impl FnMut(Instant, Result<EngineBatch<P::Output>>) -> F,
) where
    P: EngineProtocol,
    F: std::future::Future<Output = bool>,
{
    loop {
        let message = match output_socket.recv().await {
            Ok(message) => message,
            Err(error) => {
                error!(%error, "failed to receive output message");
                let _ = forward(Instant::now(), Err(Error::Transport(error))).await;
                return;
            }
        };
        let received_at = Instant::now();

        let frames = message.into_vec();
        let Some(frame) = frames.first() else {
            warn!("received empty output message; skipping");
            continue;
        };
        if frame.as_ref() == ENGINE_CORE_DEAD_SENTINEL {
            warn!("received ENGINE_CORE_DEAD sentinel from engine");
            let _ = forward(received_at, Err(Error::EngineCoreDead)).await;
            return;
        }

        let decoded = match P::decode_batch(&frames, &layout) {
            Ok(decoded) => Ok(decoded),
            Err(error) => {
                // Keep the loop running so a single bad message doesn't drop the
                // engine connection.
                warn!(%error, "failed to decode output message");
                Err(error)
            }
        };

        if !forward(received_at, decoded).await {
            warn!("output loop receiver dropped; shutting down output loop");
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use zeromq::{DealerSocket, SocketOptions};

    use super::*;
    use crate::{
        codec::encode_msgpack,
        mock_engine::{
            connect_to_frontend, default_ready_response, hello, hello_in_group, wait_for_endpoint,
            IpcNamespace, MockEngine,
        },
        protocol::vllm::{
            output::{
                EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
            },
            request::{EngineCoreRequest, EngineCoreRequestType},
            VllmProtocol,
        },
    };

    const TIMEOUT: Duration = Duration::from_secs(10);

    /// A frontend whose handshake with one mock engine (index 0) is done, that
    /// engine, and the namespace whose paths the sockets live on.
    async fn connected_frontend() -> (ConnectedTransport, MockEngine, IpcNamespace) {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let (transport, engine) = tokio::join!(
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(0),
                default_ready_response()
            ),
        );
        (
            transport.expect("frontend handshake"),
            engine.expect("mock engine connect"),
            ns,
        )
    }

    #[tokio::test]
    async fn bind_local_sockets_supports_ipc() {
        let ns = IpcNamespace::new().unwrap();
        let (input_address, _in, output_address, _out) =
            bind_local_sockets(&ns.input_endpoint(), &ns.output_endpoint())
                .await
                .unwrap();
        assert!(input_address.starts_with("ipc://"));
        assert!(output_address.starts_with("ipc://"));
    }

    #[tokio::test]
    async fn handshake_then_request_and_output_roundtrip() {
        let (transport, mut engine, _ns) = connected_frontend().await;

        // Registration surfaced the engine + its post-init config.
        assert_eq!(transport.engines.len(), 1);
        assert_eq!(
            transport.engines[0].engine_id,
            EngineId::from_engine_index(0)
        );
        assert_eq!(
            transport.engines[0].ready_response.vllm_version,
            "test-vllm-version"
        );

        let ConnectedTransport {
            mut input_send,
            output_socket,
            engines,
            ..
        } = transport;
        let engine_id = engines[0].engine_id.clone();

        // Send an Add request; the engine receives [request_type, payload].
        let request = EngineCoreRequest {
            request_id: "req-1".to_string(),
            prompt_token_ids: Some(vec![1, 2, 3]),
            ..EngineCoreRequest::default()
        };
        let payload = encode_msgpack(&request).unwrap();
        send_message(
            &mut input_send,
            &engine_id,
            EngineCoreRequestType::Add.to_frame(),
            Bytes::from(payload),
            Vec::new(),
        )
        .await
        .unwrap();

        let request_frames = engine.recv_request().await.unwrap();
        assert_eq!(request_frames[0].as_ref(), b"\x00"); // Add
        let received: EngineCoreRequest = decode_msgpack(request_frames[1].as_ref()).unwrap();
        assert_eq!(received.request_id, "req-1");
        assert_eq!(received.prompt_token_ids, Some(vec![1, 2, 3]));

        // Engine pushes a terminal output; the output loop decodes + forwards it.
        let (out_tx, mut out_rx) = mpsc::channel(4);
        #[expect(
            clippy::disallowed_methods,
            reason = "test output loop torn down when the test ends"
        )]
        let _output_loop = tokio::spawn(run_output_loop::<VllmProtocol>(
            output_socket,
            out_tx,
            Default::default(),
        ));

        let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "req-1".into(),
                new_token_ids: vec![100, 101],
                finish_reason: Some(EngineCoreFinishReason::Stop),
                ..EngineCoreOutput::default()
            }],
            finished_requests: Some(BTreeSet::from(["req-1".to_string()])),
            ..RequestBatchOutputs::default()
        });
        engine
            .send_output(vec![Bytes::from(encode_msgpack(&outputs).unwrap())])
            .await
            .unwrap();

        let batch = out_rx
            .recv()
            .await
            .expect("output delivered")
            .expect("decoded ok");
        assert_eq!(batch.outputs[0].new_token_ids, vec![100, 101]);
        assert_eq!(
            batch.outputs[0].finish_reason,
            Some(EngineCoreFinishReason::Stop)
        );
    }

    #[tokio::test]
    async fn dead_sentinel_surfaces_engine_core_dead() {
        let (transport, mut engine, _ns) = connected_frontend().await;

        let (out_tx, mut out_rx) = mpsc::channel(4);
        #[expect(
            clippy::disallowed_methods,
            reason = "test output loop torn down when the test ends"
        )]
        let _output_loop = tokio::spawn(run_output_loop::<VllmProtocol>(
            transport.output_socket,
            out_tx,
            Default::default(),
        ));

        engine
            .send_output(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
            .unwrap();
        let received = out_rx.recv().await.expect("sentinel delivered");
        assert!(matches!(received, Err(Error::EngineCoreDead)));
    }

    /// The INIT send waits under the startup clock, as the receives do: a
    /// send that cannot end fails the handshake at the clock's bound.
    #[tokio::test(start_paused = true)]
    async fn the_init_send_waits_under_the_startup_clock() {
        /// A send half whose send never ends: a peer the INIT cannot reach.
        struct StuckSendHalf;

        // The one method of the send trait in its plain form, a boxed
        // future.
        impl SocketSend for StuckSendHalf {
            fn send<'life0, 'async_trait>(
                &'life0 mut self,
                _message: ZmqMessage,
            ) -> futures::future::BoxFuture<'async_trait, std::result::Result<(), ZmqError>>
            where
                'life0: 'async_trait,
                Self: 'async_trait,
            {
                Box::pin(std::future::pending())
            }
        }

        let clock = StartupClock::new(TIMEOUT);
        let engine_id = EngineId::from_engine_index(0);
        // A bound on the paused clock far beyond the startup budget: a send
        // that outlives it did not end by the handshake's clock.
        let outcome = tokio::time::timeout(
            Duration::from_secs(3600),
            send_init_message(&mut StuckSendHalf, &engine_id, &Bytes::new(), &clock),
        )
        .await;
        assert!(
            matches!(
                outcome,
                Ok(Err(Error::HandshakeTimeout { stage: "INIT send", timeout }))
                    if timeout == TIMEOUT
            ),
            "{outcome:?}"
        );
    }

    /// READY may overlap the HELLO phase: the first engine says HELLO and
    /// READY while the second has not said HELLO yet, and both are kept.
    #[tokio::test]
    async fn a_ready_that_overlaps_the_hello_phase_is_kept() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let engines = async {
            let first = connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(0),
                default_ready_response(),
            )
            .await;
            // The frontend, idle on its socket, has taken the first READY
            // long before this pause ends; the second HELLO then finds one
            // engine known and ready and one still missing.
            tokio::time::sleep(Duration::from_millis(200)).await;
            let second = connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(1),
                default_ready_response(),
            )
            .await;
            (first, second)
        };
        let (transport, (first, second)) = tokio::join!(
            connect_handshake(&handshake, 2, &input, &output, TIMEOUT),
            engines
        );
        let transport = transport.expect("frontend handshake");
        first.expect("first mock engine");
        second.expect("second mock engine");
        let mut ids: Vec<EngineId> = transport
            .engines
            .iter()
            .map(|engine| engine.engine_id.clone())
            .collect();
        ids.sort();
        assert_eq!(
            ids,
            vec![
                EngineId::from_engine_index(0),
                EngineId::from_engine_index(1)
            ]
        );
    }

    /// A handshake not told its engine count awaits the group the first
    /// engine's HELLO declares: both ranks of a declared group of two are
    /// connected, whichever dials first.
    #[tokio::test]
    async fn a_handshake_given_no_count_awaits_the_group_the_engines_declare() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let rank = |index: u32| {
            let handshake = handshake.clone();
            async move {
                hello_in_group(&handshake, EngineId::from_engine_index(index), Some(2))
                    .await?
                    .ready(default_ready_response())
                    .await
            }
        };
        let (transport, first, second) = tokio::join!(
            connect_handshake(&handshake, EngineCount::Declared, &input, &output, TIMEOUT),
            rank(1),
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                rank(0).await
            },
        );
        let transport = transport.expect("frontend handshake");
        first.expect("first mock engine");
        second.expect("second mock engine");
        assert_eq!(transport.engines.len(), 2);
    }

    /// A rank that declares a different group size than the handshake
    /// awaits (the size the first rank declared, or the caller's count) is
    /// warned about, not refused: the size already settled stands and the
    /// handshake completes with that many ranks.
    #[tokio::test]
    async fn a_rank_declaring_another_group_size_is_warned_about_and_the_handshake_proceeds() {
        for count in [EngineCount::Declared, EngineCount::Exactly(2)] {
            let ns = IpcNamespace::new().unwrap();
            let (handshake, input, output) = (
                ns.handshake_endpoint(),
                ns.input_endpoint(),
                ns.output_endpoint(),
            );
            // The first rank to speak settles the size at two; the second
            // declares three, dialing only once the first holds its INIT (the
            // frontend answers INIT per HELLO), so the order never depends on
            // timing. Both READYs then run together.
            let ranks = async {
                let first =
                    hello_in_group(&handshake, EngineId::from_engine_index(0), Some(2)).await?;
                let second =
                    hello_in_group(&handshake, EngineId::from_engine_index(1), Some(3)).await?;
                tokio::try_join!(
                    first.ready(default_ready_response()),
                    second.ready(default_ready_response())
                )
            };
            let (transport, engines) = tokio::join!(
                connect_handshake(&handshake, count, &input, &output, TIMEOUT),
                ranks,
            );
            let transport = transport.expect("frontend handshake");
            engines.expect("both mock engines");
            assert_eq!(transport.engines.len(), 2, "{count:?}");
        }
    }

    /// An engine that declares no group dials alone: a handshake not told its
    /// count connects it by itself, as a handshake told one does.
    #[tokio::test]
    async fn an_engine_that_declares_no_group_is_awaited_alone() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let (transport, engine) = tokio::join!(
            connect_handshake(&handshake, EngineCount::Declared, &input, &output, TIMEOUT),
            connect_to_frontend(
                &handshake,
                EngineId::from_engine_index(0),
                default_ready_response()
            ),
        );
        engine.expect("mock engine");
        assert_eq!(transport.expect("frontend handshake").engines.len(), 1);
    }

    /// Once every expected engine has said HELLO, a further HELLO is refused
    /// with the "after INIT phase" error.
    #[tokio::test]
    async fn a_hello_after_every_engine_is_known_is_refused() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let mocks_handshake = handshake.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "the mock engines are torn down when the test ends"
        )]
        let mocks = tokio::spawn(async move {
            // The one expected engine has said HELLO and holds its INIT; a
            // second engine's HELLO arrives while the first is not ready.
            let _first = hello(&mocks_handshake, EngineId::from_engine_index(0))
                .await
                .expect("first HELLO");
            let _second = hello(&mocks_handshake, EngineId::from_engine_index(1)).await;
        });
        let Err(err) = connect_handshake(&handshake, 1, &input, &output, TIMEOUT).await else {
            panic!("a HELLO after every engine is known must be refused");
        };
        mocks.abort();
        let message = format!("{err:?}");
        assert!(
            message.contains("duplicate HELLO") && message.contains("after INIT phase"),
            "{message}"
        );
    }

    /// An engine says HELLO once, so a second HELLO from an engine between
    /// INIT and READY is a restarted engine process: it is greeted again and
    /// connects, where refusing it would leave the new process waiting for
    /// an INIT that never comes.
    #[tokio::test]
    async fn a_second_hello_from_an_engine_still_initialising_is_greeted_again() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let engine = async {
            // The first process says HELLO, holds its INIT and dies loading;
            // the frontend hears nothing of that.
            let first = hello(&handshake, EngineId::from_engine_index(0))
                .await
                .expect("first HELLO");
            // Its replacement says HELLO under the same identity, is greeted
            // again, loads, and says READY.
            let second = hello(&handshake, EngineId::from_engine_index(0))
                .await
                .expect("second HELLO");
            let connected = second.ready(default_ready_response()).await;
            drop(first);
            connected
        };
        let (transport, engine) = tokio::join!(
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
            engine
        );
        let transport = transport.expect("frontend handshake");
        engine.expect("restarted mock engine");
        assert_eq!(transport.engines.len(), 1);
        assert_eq!(
            transport.engines[0].engine_id,
            EngineId::from_engine_index(0)
        );
    }

    /// A handshake given leader-owned `parallel_config` values delivers that
    /// exact map in `INIT` to every engine, including a restarted engine that
    /// sends a second `HELLO` between `INIT` and `READY`.
    #[tokio::test]
    async fn parallel_config_is_sent_on_initial_and_repeated_hello() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        let parallel_config = BTreeMap::from([
            ("data_parallel_master_ip".into(), "10.0.0.5".into()),
            ("data_parallel_master_port".into(), 31005.into()),
            (
                "_data_parallel_master_port_list".into(),
                [31001, 31002].into_iter().collect(),
            ),
            ("_coord_store_port".into(), 0.into()),
            ("data_parallel_size".into(), 2.into()),
        ]);
        let config = HandshakeConfig {
            engine_count: EngineCount::Exactly(2),
            parallel_config: parallel_config.clone(),
        };
        let engines = async {
            let first = hello(&handshake, EngineId::from_engine_index(0)).await?;
            let restarted = hello(&handshake, EngineId::from_engine_index(0)).await?;
            let peer = hello(&handshake, EngineId::from_engine_index(1)).await?;
            assert_eq!(first.init.parallel_config, parallel_config);
            assert_eq!(restarted.init.parallel_config, parallel_config);
            assert_eq!(peer.init.parallel_config, parallel_config);
            drop(first);
            tokio::try_join!(
                restarted.ready(default_ready_response()),
                peer.ready(default_ready_response())
            )
        };
        let (transport, connected) = tokio::join!(
            connect_handshake(&handshake, config, &input, &output, TIMEOUT),
            engines
        );
        let transport = transport.expect("frontend handshake");
        connected.expect("both ranks connected");
        assert_eq!(transport.engines.len(), 2);
    }

    /// An engine says READY once: a second READY under an identity that is
    /// ready already is refused for as long as the handshake reads messages,
    /// whether the other engine of the group holds its INIT or has yet to
    /// say HELLO.
    #[tokio::test]
    async fn a_second_ready_from_a_ready_engine_is_refused() {
        let first_engine = EngineId::from_engine_index(0);
        let say = |status: &str| {
            let message = ReadyMessage {
                status: Some(status.to_string()),
                ..ReadyMessage::default()
            };
            ZmqMessage::from(encode_msgpack(&message).expect("handshake message"))
        };
        for other_engine_greeted in [true, false] {
            let ns = IpcNamespace::new().unwrap();
            let (handshake, input, output) = (
                ns.handshake_endpoint(),
                ns.input_endpoint(),
                ns.output_endpoint(),
            );
            let engines = async {
                let other = if other_engine_greeted {
                    let other = hello(&handshake, EngineId::from_engine_index(1)).await;
                    Some(other.expect("HELLO of the other engine"))
                } else {
                    None
                };
                // The mock engine says READY once and hangs up, so the first
                // engine speaks on a socket of its own: HELLO, then READY
                // twice behind its INIT.
                wait_for_endpoint(&handshake).await.expect("endpoint");
                let identity = PeerIdentity::try_from(first_engine.clone()).expect("identity");
                let mut options = SocketOptions::default();
                options.peer_identity(identity);
                let mut first = DealerSocket::with_options(options);
                first.connect(&handshake).await.expect("dial");
                first.send(say("HELLO")).await.expect("HELLO");
                first.recv().await.expect("INIT");
                first.send(say("READY")).await.expect("READY");
                first.send(say("READY")).await.expect("second READY");
                (first, other)
            };
            let (connected, _engines) = tokio::join!(
                connect_handshake(&handshake, 2, &input, &output, TIMEOUT),
                engines
            );
            let refusal = match connected {
                Err(Error::UnexpectedHandshakeMessage { message }) => message,
                other => panic!("a second READY must be refused: {:?}", other.err()),
            };
            assert_eq!(
                refusal,
                format!("duplicate READY for engine id {first_engine:?}"),
                "the other engine greeted: {other_engine_greeted}"
            );
        }
    }

    /// The frontend that answered an engine's HELLO need not be the one that
    /// hears its READY: when the frontend gave up its wait (or restarted) and
    /// bound again while the engine was loading, the engine's one READY and
    /// one input registration reach a handshake that never greeted it. They
    /// are taken as that engine's: the INIT it holds names these same
    /// addresses, and an engine says HELLO once, so waiting for another
    /// would strand it for good.
    #[tokio::test]
    async fn a_ready_from_an_engine_an_earlier_handshake_greeted_completes_the_handshake() {
        let ns = IpcNamespace::new().unwrap();
        let (handshake, input, output) = (
            ns.handshake_endpoint(),
            ns.input_endpoint(),
            ns.output_endpoint(),
        );
        // The first handshake greets the engine and gives up its READY wait
        // while the engine is still loading. Its 300 ms of silence run out in
        // that wait alone: until its HELLO is answered the engine counts as
        // alive, with a sign of life on every poll and the engine polled
        // first, so a starved host cannot spend them on the greeting.
        let alive = crate::EngineLiveness::new();
        let first_startup = StartupBudget {
            silence: Duration::from_millis(300),
            ceiling: None,
            liveness: Some(alive.clone()),
        };
        let greeted = hello(&handshake, EngineId::from_engine_index(0));
        tokio::pin!(greeted);
        let (engine, gave_up) = tokio::join!(
            biased;
            std::future::poll_fn(|cx| {
                alive.touch();
                std::future::Future::poll(greeted.as_mut(), cx)
            }),
            connect_handshake(&handshake, 1, &input, &output, first_startup),
        );
        let Err(error) = gave_up else {
            panic!("the first handshake must give up its READY wait");
        };
        assert!(
            matches!(error, Error::HandshakeTimeout { stage: "READY", .. }),
            "{error}"
        );
        let engine = engine.expect("HELLO/INIT with the first handshake");
        // The dropped listeners' socket files go on their own tasks; a real
        // frontend binds again a health probe later, the test once they are
        // gone.
        tokio::time::timeout(TIMEOUT, async {
            while [&handshake, &input, &output].into_iter().any(|endpoint| {
                endpoint
                    .strip_prefix("ipc://")
                    .is_some_and(|path| std::path::Path::new(path).exists())
            }) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("the dropped listeners' socket files go");

        // The frontend binds again; the engine's handshake socket reconnects,
        // and its READY, then its registration, arrive at the new handshake.
        let (transport, engine) = tokio::join!(
            connect_handshake(&handshake, 1, &input, &output, TIMEOUT),
            async {
                engine
                    .redial(&handshake)
                    .await?
                    .ready(default_ready_response())
                    .await
            },
        );
        let transport = transport.expect("the second handshake takes the engine");
        engine.expect("mock engine connected");
        assert_eq!(transport.engines.len(), 1);
        assert_eq!(
            transport.engines[0].engine_id,
            EngineId::from_engine_index(0)
        );
        assert_eq!(
            transport.engines[0].ready_response.vllm_version,
            "test-vllm-version"
        );
    }

    /// A handshake reads an engine's startup state once, at its READY (the
    /// check that refuses a second one), whatever the size of the group and
    /// the order of its READY messages: it walks the states at no message.
    #[tokio::test]
    async fn a_handshake_reads_one_startup_state_for_each_ready_at_any_group_size() {
        let mut read = Vec::new();
        for falling in [false, true] {
            for size in [4_u32, 16, 64] {
                let ns = IpcNamespace::new().unwrap();
                let (handshake, input, output) = (
                    ns.handshake_endpoint(),
                    ns.input_endpoint(),
                    ns.output_endpoint(),
                );
                // The identities of a group this small sort as its ranks do.
                let ids: Vec<EngineId> = (0..size).map(EngineId::from_engine_index).collect();
                let group = ids.len();
                let ranks = async {
                    let mut greeted = Vec::new();
                    for id in &ids {
                        greeted.push(hello_in_group(&handshake, id.clone(), Some(group)).await?);
                    }
                    if falling {
                        greeted.reverse();
                    }
                    let mut ready = Vec::new();
                    for rank in greeted {
                        ready.push(rank.ready(default_ready_response()).await?);
                    }
                    Ok::<_, Error>(ready)
                };
                let before = startup_states_read();
                let (transport, ranks) = tokio::join!(
                    connect_handshake(&handshake, EngineCount::Declared, &input, &output, TIMEOUT),
                    ranks,
                );
                let states_read = startup_states_read() - before;
                let transport = transport.expect("frontend handshake");
                let _ranks = ranks.expect("mock engines");
                let mut connected: Vec<EngineId> = transport
                    .engines
                    .iter()
                    .map(|engine| engine.engine_id.clone())
                    .collect();
                connected.sort();
                assert_eq!(connected, ids, "falling {falling}, a group of {group}");
                read.push((falling, group, states_read));
            }
        }
        assert_eq!(
            read,
            [
                (false, 4, 4),
                (false, 16, 16),
                (false, 64, 64),
                (true, 4, 4),
                (true, 16, 16),
                (true, 64, 64),
            ],
            "(READY in falling order, the group, the startup states read)"
        );
    }
}
