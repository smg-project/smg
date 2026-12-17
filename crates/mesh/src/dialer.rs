//! Probes, relayed probes, status broadcasts and the sync stream share a gRPC channel
//! per peer address. Reuse avoids a TCP handshake and, under mTLS, TLS setup per probe.
//! A channel reconnects after failure, including when a peer restarts at the same address.
//!
//! A pair of members shares one connection per direction. The listener gives the connection
//! more flow-control credit than one stream can hold so the sync stream leaves room for probes.

use std::{collections::HashMap, net::SocketAddr, str::FromStr, sync::Arc, time::Duration};

use parking_lot::Mutex;
use tonic::{
    transport::{Channel, Endpoint},
    Request,
};

use crate::{
    mtls::{tls_server_name, MTLSManager},
    service::gossip::{
        gossip_client::GossipClient, gossip_message, GossipMessage, NodeState, NodeUpdate,
    },
    transport::limits::MAX_MESSAGE_SIZE,
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Bounds the wait for response headers, excluding later stream frames.
/// Connection setup has its own timeout. Queueing behind calls to the same address is unbounded.
const RPC_TIMEOUT: Duration = Duration::from_secs(10);
/// HTTP/2 ping interval and pong timeout, even when idle. If a peer disappears without
/// closing its socket, two intervals suffice to detect it and the next request redials.
const KEEP_ALIVE: Duration = Duration::from_secs(5);

pub(crate) struct Dialer {
    mtls_manager: Option<Arc<MTLSManager>>,
    channels: Mutex<HashMap<SocketAddr, Channel>>,
}

impl std::fmt::Debug for Dialer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dialer")
            .field("mtls", &self.mtls_manager.is_some())
            .field("channels", &self.channels.lock().len())
            .finish()
    }
}

impl Dialer {
    /// Presents the manager's mTLS identity or uses cleartext if no manager was supplied.
    pub(crate) fn new(mtls_manager: Option<Arc<MTLSManager>>) -> Arc<Self> {
        Arc::new(Self {
            mtls_manager,
            channels: Mutex::new(HashMap::new()),
        })
    }

    /// The node's TLS identity, for the listener's server configuration.
    pub(crate) fn mtls_manager(&self) -> Option<&Arc<MTLSManager>> {
        self.mtls_manager.as_ref()
    }

    pub(crate) async fn ping(
        &self,
        peer_node: &NodeState,
        payload: Option<gossip_message::Payload>,
    ) -> Result<NodeUpdate, tonic::Status> {
        let peer_addr = SocketAddr::from_str(&peer_node.address).map_err(|e| {
            tonic::Status::invalid_argument(format!(
                "Invalid address for node {}: {}, {}",
                peer_node.name, peer_node.address, e
            ))
        })?;
        let channel = self.channel(&peer_node.name, peer_addr).await?;
        let mut client = GossipClient::new(channel)
            .max_decoding_message_size(MAX_MESSAGE_SIZE)
            .max_encoding_message_size(MAX_MESSAGE_SIZE)
            .accept_compressed(tonic::codec::CompressionEncoding::Gzip)
            .send_compressed(tonic::codec::CompressionEncoding::Gzip);
        let response = client
            .ping_server(Request::new(GossipMessage { payload }))
            .await?;
        Ok(response.into_inner())
    }

    /// A new channel connects on its first request. Racing dials for the same
    /// address keep the first channel inserted in the cache.
    pub(crate) async fn channel(
        &self,
        peer_name: &str,
        addr: SocketAddr,
    ) -> Result<Channel, tonic::Status> {
        if let Some(channel) = self.channels.lock().get(&addr) {
            return Ok(channel.clone());
        }
        let channel = self.endpoint(peer_name, addr).await?.connect_lazy();
        Ok(self.channels.lock().entry(addr).or_insert(channel).clone())
    }

    /// For mTLS, derive the server name from the URL host. The `peer_name` fallback
    /// applies only to hostless URLs, which a socket address cannot produce.
    async fn endpoint(&self, peer_name: &str, addr: SocketAddr) -> Result<Endpoint, tonic::Status> {
        let scheme = if self.mtls_manager.is_some() {
            "https"
        } else {
            "http"
        };
        let connect_url = format!("{scheme}://{addr}");
        let mut endpoint = Endpoint::from_shared(connect_url.clone())
            .map_err(|e| {
                tonic::Status::invalid_argument(format!(
                    "Invalid endpoint for node {peer_name}: {connect_url}, {e}"
                ))
            })?
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(RPC_TIMEOUT)
            .http2_keep_alive_interval(KEEP_ALIVE)
            .keep_alive_timeout(KEEP_ALIVE)
            .keep_alive_while_idle(true);
        if let Some(mtls_manager) = &self.mtls_manager {
            let server_name = endpoint.uri().host().map_or_else(
                || peer_name.to_owned(),
                |host| tls_server_name(host).to_owned(),
            );
            let tls = mtls_manager
                .client_tls_config(&server_name)
                .await
                .map_err(|e| {
                    tonic::Status::unavailable(format!(
                        "Failed to load the mTLS identity for {peer_name}: {e}"
                    ))
                })?;
            endpoint = endpoint.tls_config(tls).map_err(|e| {
                tonic::Status::unavailable(format!(
                    "Failed to configure TLS endpoint for {peer_name}: {e}"
                ))
            })?;
        }
        Ok(endpoint)
    }

    /// Pass a membership check as `keep` to evict channels for departed peers.
    pub(crate) fn retain(&self, keep: impl Fn(&SocketAddr) -> bool) {
        self.channels.lock().retain(|addr, _| keep(addr));
    }

    #[cfg(test)]
    pub(crate) fn channel_count(&self) -> usize {
        self.channels.lock().len()
    }
}
