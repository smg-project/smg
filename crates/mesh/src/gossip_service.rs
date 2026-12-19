//! Inbound `Gossip` gRPC service (`proto/gossip.proto`).
//!
//! - `PingServer` (unary): SWIM-style ping with optional embedded `state_sync`, and `ping_req`
//!   indirect-probe forwarding. Keeps no per-call task state.
//! - `SyncStream` (bidirectional streaming): two tasks per accepted stream:
//!   - inbound handler: reads the dialer's frames through [`handle_frame`], under the idle timeout
//!     in [`next_frame`]. The first non-empty `msg.peer_id` is stored in `learned_peer`, and later
//!     frames are held to it.
//!   - sender: once a second, reads the [`RoundBatch`](crate::kv::RoundBatch) slot filled by the
//!     [`gossip_controller`](crate::gossip_controller) event loop and runs [`send_round`] for the
//!     learned peer.

use std::{net::SocketAddr, pin::Pin, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use futures::Stream;
use tokio::sync::{mpsc, watch};
use tonic::{
    transport::{
        server::{Router, TcpIncoming},
        Server,
    },
    Response, Status,
};
use tracing as log;
use tracing::instrument;

use super::{
    crdt_kv::CrdtWatermark,
    dialer::Dialer,
    metrics::{peer_connection_opened, record_ack, record_nack, record_peer_reconnect},
    partition::PartitionDetector,
    service::{
        gossip::{
            self,
            gossip_server::{Gossip, GossipServer},
            GossipMessage, NodeState, NodeStatus, NodeUpdate, Ping, PingReq, StreamMessage,
        },
        member_transition_line, notify_membership, status_of, write_member, ClusterState, Probe,
        Write,
    },
    transport::{
        limits::MAX_MESSAGE_SIZE,
        peer_stream::{handle_frame, next_frame, send_round, Frame, RoundOutcome, SenderState},
        sync_stream::build_heartbeat,
    },
};
use crate::kv::{MeshKV, RoundBatch};

/// Where a prepared gossip server accepts: a listener its caller bound, or
/// the configured address, bound when it serves.
enum Incoming {
    Listener(TcpIncoming),
    Address(SocketAddr),
}

/// A gossip server built by [`GossipService::prepare`] and not yet serving:
/// its TLS configuration, when the node has TLS material, is already built.
/// [`serve`](Self::serve) runs it until the shutdown signal completes.
pub struct PreparedGossipServer {
    router: Router,
    incoming: Incoming,
}

impl PreparedGossipServer {
    pub async fn serve<F: std::future::Future<Output = ()>>(self, signal: F) -> Result<()> {
        match self.incoming {
            Incoming::Listener(incoming) => {
                self.router
                    .serve_with_incoming_shutdown(incoming, signal)
                    .await?;
            }
            Incoming::Address(addr) => {
                self.router.serve_with_shutdown(addr, signal).await?;
            }
        }
        Ok(())
    }
}

/// Server-side handler for the `Gossip` service: one per mesh node, built by
/// `service.rs::MeshServer`. See the module doc for the tasks spawned per sync stream.
#[derive(Debug)]
pub struct GossipService {
    state: ClusterState,
    listen_addr: SocketAddr,
    advertise_addr: SocketAddr,
    self_name: String,
    partition_detector: Option<Arc<PartitionDetector>>,
    /// The node's dials: the relayed probes go through it, and the listener's
    /// TLS configuration comes from the identity it holds.
    dialer: Arc<Dialer>,
    /// The controller's per-round `RoundBatch` slot. Handlers send its `drain_entries` and the
    /// `targeted_entries` for the learned peer, so `publish_to(peer)` works in both directions.
    current_stream_batch: Option<Arc<parking_lot::RwLock<Arc<RoundBatch>>>>,
    /// Node-wide handle that owns the stream buffers, subscriber registry and chunk assembler,
    /// shared with the client-side `SyncStream` handlers.
    mesh_kv: Option<Arc<MeshKV>>,
    membership: Option<Arc<watch::Sender<u64>>>,
}

/// The HTTP/2 flow-control credit one stream on an accepted connection may hold (the server
/// default).
const STREAM_WINDOW_BYTES: u32 = 1 << 20;
/// The credit of a whole accepted connection: four streams' worth, because a peer's sync stream
/// and its probes share it.
const CONNECTION_WINDOW_BYTES: u32 = 4 << 20;

impl GossipService {
    pub fn new(
        state: ClusterState,
        listen_addr: SocketAddr,
        advertise_addr: SocketAddr,
        self_name: &str,
    ) -> Self {
        Self {
            state,
            listen_addr,
            advertise_addr,
            self_name: self_name.to_string(),
            partition_detector: None,
            dialer: Dialer::new(None),
            current_stream_batch: None,
            mesh_kv: None,
            membership: None,
        }
    }

    pub fn with_current_stream_batch(
        mut self,
        current_stream_batch: Arc<parking_lot::RwLock<Arc<RoundBatch>>>,
    ) -> Self {
        self.current_stream_batch = Some(current_stream_batch);
        self
    }

    pub fn with_mesh_kv(mut self, mesh_kv: Arc<MeshKV>) -> Self {
        self.mesh_kv = Some(mesh_kv);
        self
    }

    pub fn with_partition_detector(mut self, partition_detector: Arc<PartitionDetector>) -> Self {
        self.partition_detector = Some(partition_detector);
        self
    }

    /// The node's dialer; with its TLS identity, the listener serves TLS.
    pub(crate) fn with_dialer(mut self, dialer: Arc<Dialer>) -> Self {
        self.dialer = dialer;
        self
    }

    pub(crate) fn with_membership_watch(mut self, membership: Arc<watch::Sender<u64>>) -> Self {
        self.membership = Some(membership);
        self
    }

    /// The tonic server. With TLS material, its TLS configuration is built here from the files the
    /// mTLS manager reads, so material that exists but cannot be used fails here, not where the
    /// server is polled.
    async fn server_builder(&self) -> Result<Server> {
        // The server default gives the connection no more credit than one stream (1 MiB), so a
        // busy stream reader could starve the probes that share it until a deadline marked this
        // node Suspected.
        let mut server = Server::builder()
            .initial_stream_window_size(STREAM_WINDOW_BYTES)
            .initial_connection_window_size(CONNECTION_WINDOW_BYTES);
        if let Some(mtls_manager) = self.dialer.mtls_manager() {
            let tls = mtls_manager
                .server_tls_config()
                .await
                .context("the mesh TLS material cannot be read")?;
            server = server.tls_config(tls).context(
                "the mesh TLS material cannot be used for the mesh listener (the node \
                 certificate, its private key or the CA certificate)",
            )?;
            log::info!(
                "Mesh listener {} is prepared to serve TLS with the node certificate",
                self.listen_addr
            );
        }
        Ok(server)
    }

    /// Builds this service's server without serving: on `listener` when given (the caller bound
    /// it), else on the configured listen address, bound when it serves. Everything that can fail
    /// before serving, the TLS configuration first, fails here, so a caller learns of it before it
    /// serves anything itself.
    pub async fn prepare(
        self,
        listener: Option<tokio::net::TcpListener>,
    ) -> Result<PreparedGossipServer> {
        let incoming = match listener {
            // As the address path does (tonic's default): TCP_NODELAY, no keepalive.
            Some(listener) => {
                Incoming::Listener(TcpIncoming::from(listener).with_nodelay(Some(true)))
            }
            None => Incoming::Address(self.listen_addr),
        };
        let mut server = self.server_builder().await?;
        let service = GossipServer::new(self)
            .max_decoding_message_size(MAX_MESSAGE_SIZE)
            .max_encoding_message_size(MAX_MESSAGE_SIZE)
            .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
            .send_compressed(tonic::codec::CompressionEncoding::Gzip);
        Ok(PreparedGossipServer {
            router: server.add_service(service),
            incoming,
        })
    }

    /// A live node raises its own version past a peer's later one so its
    /// next leave wins. A peer that missed the leave and probed the stopped
    /// node can have a suspicion at the same version as the leave.
    fn merge_state(&self, incoming_nodes: Vec<NodeState>) -> bool {
        let mut updated = false;
        let mut changed = false;
        {
            let mut state = self.state.write();
            for node in incoming_nodes {
                let Some((held, entry)) =
                    write_member(&mut state, &self.self_name, Write::Peer(node))
                else {
                    continue;
                };
                updated = true;
                if held.as_ref() != Some(&entry) {
                    changed = true;
                }
                match held {
                    _ if entry.name == self.self_name => {}
                    None => log::info!(
                        "{}",
                        member_transition_line(&entry, "joined this node's table")
                    ),
                    Some(held) if held.status != entry.status => log::info!(
                        "{}",
                        member_transition_line(
                            &entry,
                            format_args!("a peer's table; was {:?}", status_of(&held))
                        )
                    ),
                    Some(_) => {}
                }
            }
            if updated {
                log::info!("Cluster state updated. Current nodes: {}", state.len());
            }
        }
        if changed {
            if let Some(tx) = &self.membership {
                notify_membership(tx);
            }
        }
        updated
    }
}

#[tonic::async_trait]
impl Gossip for GossipService {
    type SyncStreamStream =
        Pin<Box<dyn Stream<Item = Result<StreamMessage, Status>> + Send + 'static>>;

    #[instrument(fields(name = %self.self_name), skip(self, request))]
    async fn ping_server(
        &self,
        request: tonic::Request<GossipMessage>,
    ) -> std::result::Result<Response<NodeUpdate>, Status> {
        let message = request.into_inner();
        match message.payload {
            Some(gossip::gossip_message::Payload::Ping(ping)) => {
                log::trace!("Received {:?}", ping);
                if let Some(stat_sync) = ping.state_sync {
                    log::debug!("Merging state from Ping: {} nodes", stat_sync.nodes.len());
                    self.merge_state(stat_sync.nodes);
                }
                let current_status = {
                    let state = self.state.read();
                    state
                        .get(&self.self_name)
                        .map(|n| n.status)
                        .unwrap_or(NodeStatus::Alive as i32)
                };
                Ok(Response::new(NodeUpdate {
                    name: self.self_name.clone(),
                    address: self.advertise_addr.to_string(),
                    status: current_status,
                }))
            }
            Some(gossip::gossip_message::Payload::PingReq(PingReq { node: Some(node) })) => {
                log::debug!("PingReq to node {} addr:{}", node.name, node.address);
                if !Probe::can_relay(&self.state.read(), &self.self_name, &node) {
                    return Err(Status::not_found(
                        "PingReq names no member this node holds at that address",
                    ));
                }
                // The relayed probe carries no table: the asker's is not this node's to send,
                // and the asker is waiting for the target's own answer.
                let probe = gossip::gossip_message::Payload::Ping(Ping { state_sync: None });
                let res = self.dialer.ping(&node, Some(probe)).await?;
                Ok(Response::new(res))
            }
            _ => Err(Status::invalid_argument("Invalid message payload")),
        }
    }

    #[instrument(fields(name = %self.self_name), skip(self, request))]
    async fn sync_stream(
        &self,
        request: tonic::Request<tonic::Streaming<StreamMessage>>,
    ) -> Result<Response<Self::SyncStreamStream>, Status> {
        let mut incoming = request.into_inner();
        let self_name = self.self_name.clone();
        let mesh_kv = self.mesh_kv.clone();

        const CHANNEL_CAPACITY: usize = 128;
        let (tx, rx) = mpsc::channel::<Result<StreamMessage, Status>>(CHANNEL_CAPACITY);

        // Unlike the dialer, the acceptor is not told its peer's name: it learns it from the first
        // inbound frame. The sender filters `targeted_entries` by it.
        let learned_peer: Arc<parking_lot::RwLock<Option<String>>> =
            Arc::new(parking_lot::RwLock::new(None));

        // Per-peer CRDT send watermark: the highest version acked per key. The sender filters the
        // op-log by it; the inbound handler advances it on CrdtAck. Per key, so a dropped or late
        // op delays only that key (resent next round), never strands it.
        let acked: Arc<parking_lot::RwLock<CrdtWatermark>> =
            Arc::new(parking_lot::RwLock::new(CrdtWatermark::new()));

        // Server-side sender: the shared round every second, for the peer once it is learned
        // (until then only the CRDT ops go out). Skipped when no current_stream_batch is attached.
        let sender_handle = if let Some(stream_batch_handle) = self.current_stream_batch.clone() {
            let tx_sender = tx.clone();
            let self_name_sender = self_name.clone();
            let learned_peer_sender = learned_peer.clone();
            let acked_sender = acked.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "server-side sender bound to sync_stream lifetime; terminates when channel closes or handle is aborted on disconnect"
            )]
            Some(tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(1));
                let mut sequence_counter: u64 = 0;
                let mut sender = SenderState::default();

                loop {
                    interval.tick().await;

                    // Tonic dropped the response stream (`rx`), so nothing reads this channel:
                    // exit instead of looping forever, which matters when the peer never
                    // identifies (so we never reach try_send to learn the channel is closed).
                    if tx_sender.is_closed() {
                        return;
                    }

                    let stream_batch = stream_batch_handle.read().clone();
                    let peer = learned_peer_sender.read().clone();
                    let outcome = send_round(
                        &mut sender,
                        &stream_batch,
                        peer.as_deref(),
                        &acked_sender,
                        &self_name_sender,
                        &mut || {
                            sequence_counter += 1;
                            sequence_counter
                        },
                        &tx_sender,
                    );
                    if outcome == RoundOutcome::Closed {
                        return;
                    }
                }
            }))
        } else {
            None
        };

        let learned_peer_inbound = learned_peer.clone();
        let acked_inbound = acked.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "server-side inbound handler bound to sync_stream lifetime; terminates when the stream closes"
        )]
        tokio::spawn(async move {
            // The dialer's name comes with its first frame; the stream is counted under that name
            // only, so no series carries a placeholder. `counted` drops the count when the task
            // ends, however it ends.
            let mut peer_id = String::new();
            let mut counted = None;
            let mut sequence: u64 = 0;

            let mut peer_arc: Arc<str> = Arc::from("");
            while let Some(msg) = next_frame(&mut incoming, &peer_id).await {
                // Bind peer_id to the first non-empty inbound id; a later frame with a different
                // peer_id (empty or otherwise) is an identity change and closes the stream.
                // A pre-mTLS-binding defence: mTLS-derived identity is the authoritative
                // long-term fix.
                if peer_id.is_empty() {
                    if !msg.peer_id.is_empty() {
                        peer_id = msg.peer_id.clone();
                        peer_arc = Arc::from(peer_id.as_str());
                        counted = Some(peer_connection_opened(&peer_id));
                        *learned_peer_inbound.write() = Some(peer_id.clone());
                    }
                } else if msg.peer_id != peer_id {
                    log::warn!(
                        expected_peer_id = %peer_id,
                        received_peer_id = %msg.peer_id,
                        "peer_id changed mid-stream; closing sync_stream"
                    );
                    break;
                }
                sequence = sequence.max(msg.sequence);

                let frame = handle_frame(
                    msg,
                    &peer_arc,
                    &self_name,
                    mesh_kv.as_deref(),
                    &acked_inbound,
                    &mut || sequence,
                    &tx,
                )
                .await;
                match frame {
                    // The dialer names itself with a heartbeat; the acceptor answers each one.
                    Frame::Heartbeat => {
                        if tx
                            .send(Ok(build_heartbeat(sequence, &self_name)))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                    Frame::Continue | Frame::Ack { success: None, .. } => {}
                    Frame::Ack {
                        success: Some(success),
                        ..
                    } => record_ack(&peer_id, success),
                    Frame::Nack { .. } => record_nack(&peer_id),
                    Frame::PeerMismatch => break,
                }
            }

            // The stream is over: the guard drops its count and its end is counted under the
            // learned name. A stream that closed before its first frame named the dialer was never
            // a peer connection: nothing is recorded.
            if counted.take().is_some() {
                record_peer_reconnect(&peer_id);
            }
            if let Some(handle) = sender_handle {
                handle.abort();
            }
        });

        let output_stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(
            Box::pin(output_stream) as Self::SyncStreamStream
        ))
    }
}

#[cfg(test)]
#[path = "../tests/unit/gossip_service/tests.rs"]
mod tests;
