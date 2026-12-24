use std::{net::SocketAddr, pin::Pin, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use futures::Stream;
use tokio::sync::{mpsc, oneshot, watch};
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
    membership::{
        member_transition_line, notify_membership, status_of, write_member, ClusterState, Probe,
        Write,
    },
    metrics::{peer_connection_opened, record_ack, record_nack, record_peer_reconnect},
    partition::PartitionDetector,
    service::gossip::{
        self,
        gossip_server::{Gossip, GossipServer},
        GossipMessage, NodeState, NodeStatus, NodeUpdate, Ping, PingReq, StreamMessage,
    },
    transport::{
        hints::wait_for_round,
        limits::MAX_MESSAGE_SIZE,
        peer_stream::{handle_frame, next_frame, send_round, Frame, RoundOutcome, SenderState},
        sync_stream::build_heartbeat,
    },
};
use crate::kv::{MeshKV, RoundBatch};

enum Incoming {
    Listener(TcpIncoming),
    Address(SocketAddr),
}

/// A gossip server built by [`GossipService::prepare`] and not yet serving: its TLS configuration,
/// when the node has TLS material, is already built.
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
/// `service.rs::MeshServer`.
#[derive(Debug)]
pub struct GossipService {
    state: ClusterState,
    listen_addr: SocketAddr,
    advertise_addr: SocketAddr,
    self_name: String,
    partition_detector: Option<Arc<PartitionDetector>>,
    dialer: Arc<Dialer>,
    current_stream_batch: Option<Arc<parking_lot::RwLock<Arc<RoundBatch>>>>,
    mesh_kv: Option<Arc<MeshKV>>,
    membership: Option<Arc<watch::Sender<u64>>>,
}

const STREAM_WINDOW_BYTES: u32 = 1 << 20;
/// Four streams' worth, because a peer's sync stream and its probes share it.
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

    pub(crate) fn with_dialer(mut self, dialer: Arc<Dialer>) -> Self {
        self.dialer = dialer;
        self
    }

    pub(crate) fn with_membership_watch(mut self, membership: Arc<watch::Sender<u64>>) -> Self {
        self.membership = Some(membership);
        self
    }

    /// Material that exists but cannot be used fails here, not where the server is polled.
    async fn server_builder(&self) -> Result<Server> {
        // The server default gives the connection no more credit than one stream (1 MiB), so a busy
        // stream reader could starve the probes that share it until this node is marked Suspected.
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

    /// Builds the server without serving it, on `listener` when given, else on the configured
    /// listen address, which is bound only when it serves.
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

    /// A live node raises its own version past a peer's later one so its next leave wins.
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

        let mut identify = None;

        let acked: Arc<parking_lot::RwLock<CrdtWatermark>> =
            Arc::new(parking_lot::RwLock::new(CrdtWatermark::new()));

        let sender_handle = if let Some(stream_batch_handle) = self.current_stream_batch.clone() {
            let tx_sender = tx.clone();
            let self_name_sender = self_name.clone();
            let (peer_tx, mut learned_peer) = oneshot::channel();
            identify = Some(peer_tx);
            let acked_sender = acked.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "server-side sender bound to sync_stream lifetime; terminates when channel closes or handle is aborted on disconnect"
            )]
            Some(tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(1));
                let mut sequence_counter: u64 = 0;
                let mut sender = SenderState::default();
                let mut peer: Option<String> = None;
                let mut hints = None;
                let mut next_sequence = || {
                    sequence_counter += 1;
                    sequence_counter
                };

                loop {
                    tokio::select! {
                        biased;
                        // This arm runs at most once. Before identification
                        // ticks still send CRDT ops, just as on a quiet stream.
                        learned = &mut learned_peer, if peer.is_none() => {
                            let Ok((id, subscription)) = learned else { return };
                            peer = Some(id);
                            hints = subscription;
                            continue;
                        }
                        open = wait_for_round(
                            &mut interval,
                            &mut hints,
                            &tx_sender,
                            &self_name_sender,
                            &mut next_sequence,
                            Ok,
                        ) => if !open { return; }
                    }

                    let stream_batch = stream_batch_handle.read().clone();
                    let outcome = send_round(
                        &mut sender,
                        &stream_batch,
                        peer.as_deref(),
                        &acked_sender,
                        &self_name_sender,
                        &mut next_sequence,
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

        let acked_inbound = acked.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "server-side inbound handler bound to sync_stream lifetime; terminates when the stream closes"
        )]
        tokio::spawn(async move {
            let mut peer_id = String::new();
            let mut counted = None;
            let mut sequence: u64 = 0;

            let mut peer_arc: Arc<str> = Arc::from("");
            while let Some(msg) = next_frame(&mut incoming, &peer_id).await {
                // Bind peer_id to the first non-empty inbound id; a later frame with a different
                // peer_id (empty or otherwise) closes the stream.
                if peer_id.is_empty() {
                    if !msg.peer_id.is_empty() {
                        peer_id = msg.peer_id.clone();
                        peer_arc = Arc::from(peer_id.as_str());
                        counted = Some(peer_connection_opened(&peer_id));
                        if let Some(notify) = identify.take() {
                            let hints = mesh_kv
                                .as_deref()
                                .and_then(|kv| kv.subscribe_hints(&peer_id));
                            let _ = notify.send((peer_id.clone(), hints));
                        }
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
