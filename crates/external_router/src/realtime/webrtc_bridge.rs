//! WebRTC-to-WebRTC relay bridge: SMG terminates the client-facing and upstream-facing peer
//! connections and relays data-channel messages and audio RTP between them.

use std::{
    borrow::Cow,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    sync::Arc,
    time::{Duration, Instant},
};

use str0m::{
    change::{SdpAnswer, SdpOffer},
    channel::{ChannelData, ChannelId},
    media::{Direction, MediaKind, Mid},
    net::{Protocol, Receive},
    rtp::{RtpPacket, RtpWrite},
    Candidate, Event, Input, Output, Rtc, RtcConfig,
};
use tokio::net::UdpSocket;
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, trace, warn};

use super::{
    proxy,
    registry::{ConnectionState, RealtimeRegistry},
};
use crate::upstream_body;

/// A live call carries constant RTP and ICE/DTLS keepalives, so this much silence means the peer
/// vanished without `Event::Closed`.
const BRIDGE_MAX_IDLE: Duration = Duration::from_secs(60);

const BRIDGE_MAX_SESSION: Duration = Duration::from_secs(4 * 60 * 60);

fn bridge_should_time_out(session_elapsed: Duration, idle_elapsed: Duration) -> bool {
    session_elapsed > BRIDGE_MAX_SESSION || idle_elapsed > BRIDGE_MAX_IDLE
}

/// `true` = success (client hangup, cancellation, or max-session with both peers healthy); `false`
/// = worker failure while the client was still connected, recorded as a 502.
fn bridge_ended_successfully(
    cancelled: bool,
    upstream_timed_out: bool,
    client_alive: bool,
    upstream_alive: bool,
) -> bool {
    cancelled || !client_alive || (!upstream_timed_out && upstream_alive)
}

/// Error returned by [`WebRtcBridge::setup`].
#[derive(Debug)]
pub enum BridgeSetupError {
    /// Upstream returned a non-success HTTP status (e.g. 401, 400); carries the answer as read by
    /// [`upstream_body::read_error`], so the caller answers under that status instead of a 502.
    UpstreamHttp { error: upstream_body::UpstreamError },
    /// Any other setup failure (network, SDP parsing, ICE, etc.).
    Other(anyhow::Error),
}

impl std::fmt::Display for BridgeSetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UpstreamHttp { error } => {
                write!(f, "Upstream SDP exchange failed: status={}", error.status)
            }
            Self::Other(e) => write!(f, "{e}"),
        }
    }
}

impl From<anyhow::Error> for BridgeSetupError {
    fn from(err: anyhow::Error) -> Self {
        Self::Other(err)
    }
}

impl From<std::io::Error> for BridgeSetupError {
    fn from(err: std::io::Error) -> Self {
        Self::Other(err.into())
    }
}

impl From<reqwest::Error> for BridgeSetupError {
    fn from(err: reqwest::Error) -> Self {
        // The client's text ends with the request URL, its query kept, and
        // the setup's failure line writes the text.
        Self::Other(err.without_url().into())
    }
}

impl From<str0m::RtcError> for BridgeSetupError {
    fn from(err: str0m::RtcError) -> Self {
        Self::Other(err.into())
    }
}

impl From<str0m::error::IceError> for BridgeSetupError {
    fn from(err: str0m::error::IceError) -> Self {
        Self::Other(err.into())
    }
}

impl From<str0m::error::SdpError> for BridgeSetupError {
    fn from(err: str0m::error::SdpError) -> Self {
        Self::Other(err.into())
    }
}

/// Opaque handle returned by [`WebRtcBridge::setup`] that the caller can `tokio::spawn` to run the
/// relay loop.
pub struct WebRtcBridge {
    client_rtc: Rtc,
    client_socket: UdpSocket,
    /// The `destination` of `Receive::new`, so str0m matches packets.
    client_candidate_addr: SocketAddr,

    upstream_rtc: Rtc,
    upstream_socket: UdpSocket,
    upstream_candidate_addr: SocketAddr,

    client_channel: Option<ChannelId>,
    upstream_channel: Option<ChannelId>,
    /// `true` only after `Event::ChannelOpen` for `upstream_channel`, which is `Some` from
    /// construction, before DTLS + SCTP complete.
    upstream_channel_ready: bool,

    upstream_audio_mid: Option<Mid>,
    client_audio_mid: Option<Mid>,

    pending_to_client: Vec<(bool, Vec<u8>)>,

    pending_to_upstream: Vec<(bool, Vec<u8>)>,

    call_id: String,
    cancel_token: CancellationToken,
}

impl WebRtcBridge {
    /// Once this returns, the caller should register the call, spawn `bridge.run()`, and return the
    /// SDP answer to the client.
    #[expect(
        clippy::too_many_arguments,
        reason = "setup requires all connection parameters"
    )]
    pub async fn setup(
        client_sdp_offer_str: &str,
        upstream_url: &str,
        auth_header: &str,
        session_config: Option<serde_json::Value>,
        call_id: String,
        http_client: &reqwest::Client,
        bind_addr: IpAddr,
        stun_server: Option<SocketAddr>,
        model: &str,
    ) -> Result<(Self, String), BridgeSetupError> {
        Self::setup_on_send(
            client_sdp_offer_str,
            upstream_url,
            auth_header,
            session_config,
            call_id,
            http_client,
            bind_addr,
            stun_server,
            model,
            || {},
        )
        .await
    }

    /// [`Self::setup`] that calls `on_send` just before it sends the offer upstream.
    #[expect(
        clippy::too_many_arguments,
        reason = "setup requires all connection parameters"
    )]
    pub async fn setup_on_send(
        client_sdp_offer_str: &str,
        upstream_url: &str,
        auth_header: &str,
        session_config: Option<serde_json::Value>,
        call_id: String,
        http_client: &reqwest::Client,
        bind_addr: IpAddr,
        stun_server: Option<SocketAddr>,
        model: &str,
        on_send: impl FnOnce(),
    ) -> Result<(Self, String), BridgeSetupError> {
        let Some(client_sdp_offer) = sha256_fingerprints_only(client_sdp_offer_str) else {
            return Err(anyhow::anyhow!("client SDP offer names no sha-256 fingerprint").into());
        };

        // Loopback can't reach external servers, so the upstream socket falls back to the
        // unspecified address of its family.
        let upstream_bind = match bind_addr {
            IpAddr::V4(ip) if ip.is_loopback() => IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            IpAddr::V6(ip) if ip.is_loopback() => IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            other => other,
        };

        let client_candidate_ip = resolve_candidate_ip(bind_addr, stun_server).await?;
        let upstream_candidate_ip = resolve_candidate_ip(upstream_bind, stun_server).await?;

        let client_socket = UdpSocket::bind(SocketAddr::new(bind_addr, 0)).await?;
        let upstream_socket = UdpSocket::bind(SocketAddr::new(upstream_bind, 0)).await?;

        let client_candidate =
            SocketAddr::new(client_candidate_ip, client_socket.local_addr()?.port());
        let upstream_candidate =
            SocketAddr::new(upstream_candidate_ip, upstream_socket.local_addr()?.port());

        let upstream_srflx = match stun_server {
            Some(stun) => {
                let srflx = stun_gather_srflx(&upstream_socket, stun).await;
                if srflx.is_some() {
                    info!(upstream_srflx = ?srflx, "STUN gathering complete");
                } else {
                    warn!(%stun, "STUN gathering failed for upstream socket");
                }
                srflx
            }
            None => None,
        };

        debug!(
            client_candidate = %client_candidate,
            upstream_candidate = %upstream_candidate,
            "Bound UDP sockets for WebRTC bridge"
        );

        let now = Instant::now();
        let mut upstream_rtc = RtcConfig::new().set_rtp_mode(true).build(now);
        upstream_rtc.add_local_candidate(Candidate::host(upstream_candidate, Protocol::Udp)?);
        if let Some(srflx) = upstream_srflx {
            upstream_rtc.add_local_candidate(Candidate::server_reflexive(
                srflx,
                upstream_candidate,
                Protocol::Udp,
            )?);
        }

        let mut sdp_api = upstream_rtc.sdp_api();
        let upstream_audio_mid =
            sdp_api.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
        let upstream_channel_id = sdp_api.add_channel("oai-events".to_string());
        let (upstream_offer, pending) = sdp_api
            .apply()
            .ok_or_else(|| anyhow::anyhow!("SDP apply produced no offer"))?;

        on_send();
        let upstream_answer = send_sdp_to_upstream(
            http_client,
            upstream_url,
            auth_header,
            &upstream_offer.to_sdp_string(),
            session_config,
            model,
        )
        .await?;

        upstream_rtc
            .sdp_api()
            .accept_answer(pending, upstream_answer)?;

        // ICE-lite: SMG only responds to the browser's connectivity checks, so it need not resolve
        // the mDNS candidates the browser may advertise.
        let mut client_rtc = RtcConfig::new()
            .set_rtp_mode(true)
            .set_ice_lite(true)
            .build(Instant::now());
        client_rtc.add_local_candidate(Candidate::host(client_candidate, Protocol::Udp)?);

        let client_offer = SdpOffer::from_sdp_string(&client_sdp_offer)?;
        let client_answer = client_rtc.sdp_api().accept_offer(client_offer)?;
        let client_audio_mid = find_audio_mid(&client_rtc);

        let answer_sdp = client_answer.to_sdp_string();

        // Log sanitized SDP metadata only: the raw SDP holds ICE credentials, candidate IPs and
        // DTLS fingerprints.
        let ice_candidates = answer_sdp
            .lines()
            .filter(|l| l.starts_with("a=candidate:"))
            .count();
        let has_ice_credentials = answer_sdp.contains("a=ice-ufrag:");
        let dtls_fingerprint_algo = answer_sdp
            .lines()
            .find(|l| l.starts_with("a=fingerprint:"))
            .and_then(|l| l.strip_prefix("a=fingerprint:"))
            .and_then(|l| l.split_whitespace().next())
            .unwrap_or("none");
        let codec_names: Vec<&str> = answer_sdp
            .lines()
            .filter_map(|l| l.strip_prefix("a=rtpmap:"))
            .filter_map(|l| l.split_whitespace().nth(1))
            .filter_map(|l| l.split('/').next())
            .collect();
        info!(
            call_id,
            ?upstream_audio_mid,
            ?client_audio_mid,
            ice_candidates,
            has_ice_credentials,
            dtls_fingerprint_algo,
            ?codec_names,
            "WebRTC bridge SDP exchange complete"
        );

        Ok((
            Self {
                client_rtc,
                client_socket,
                client_candidate_addr: client_candidate,
                upstream_rtc,
                upstream_socket,
                upstream_candidate_addr: upstream_candidate,
                client_channel: None,
                pending_to_client: Vec::new(),
                upstream_channel: Some(upstream_channel_id),
                upstream_channel_ready: false,
                pending_to_upstream: Vec::new(),
                upstream_audio_mid: Some(upstream_audio_mid),
                client_audio_mid,
                call_id,
                cancel_token: CancellationToken::new(),
            },
            answer_sdp,
        ))
    }

    /// Replace the bridge's cancel token with the registry's token so that hangup cancellation is
    /// observed by the relay loop.
    pub fn set_cancel_token(&mut self, token: CancellationToken) {
        self.cancel_token = token;
    }

    /// Returns `true` if the session ended normally, `false` if the upstream died or went silent
    /// while the client was still connected.
    pub async fn run(mut self, registry: Arc<RealtimeRegistry>) -> bool {
        registry.set_call_state(&self.call_id, ConnectionState::Connected);

        let mut buf_client = vec![0u8; 4096];
        let mut buf_upstream = vec![0u8; 4096];

        let mut cancelled = false;
        let mut upstream_timed_out = false;

        // The last valid packet is tracked per peer so one silent side is detected while the other
        // keeps sending; a shared timer would be refreshed.
        let session_start = Instant::now();
        let mut client_last_activity = Instant::now();
        let mut upstream_last_activity = Instant::now();

        let t_c = self.process_outputs(Side::Client).await;
        let t_u = self.process_outputs(Side::Upstream).await;
        let mut next_timeout = earliest_timeout(t_c, t_u);

        loop {
            let sleep_dur = next_timeout.saturating_duration_since(Instant::now());

            tokio::select! {
                result = self.client_socket.recv_from(&mut buf_client) => {
                    if self.handle_udp_recv(result, &buf_client, Side::Client) {
                        client_last_activity = Instant::now();
                    }
                }

                result = self.upstream_socket.recv_from(&mut buf_upstream) => {
                    if self.handle_udp_recv(result, &buf_upstream, Side::Upstream) {
                        upstream_last_activity = Instant::now();
                    }
                }

                () = tokio::time::sleep(sleep_dur) => {
                    let now = Instant::now();
                    let _ = self.client_rtc.handle_input(Input::Timeout(now));
                    let _ = self.upstream_rtc.handle_input(Input::Timeout(now));
                }

                () = self.cancel_token.cancelled() => {
                    debug!(call_id = self.call_id, "WebRTC bridge cancelled");
                    cancelled = true;
                    break;
                }
            }

            let t_c = self.process_outputs(Side::Client).await;
            let t_u = self.process_outputs(Side::Upstream).await;
            next_timeout = earliest_timeout(t_c, t_u);

            let client_idle = client_last_activity.elapsed();
            let upstream_idle = upstream_last_activity.elapsed();
            if bridge_should_time_out(session_start.elapsed(), client_idle.max(upstream_idle)) {
                upstream_timed_out = upstream_idle > BRIDGE_MAX_IDLE;
                warn!(
                    call_id = self.call_id,
                    session_secs = session_start.elapsed().as_secs(),
                    client_idle_secs = client_idle.as_secs(),
                    upstream_idle_secs = upstream_idle.as_secs(),
                    "WebRTC bridge timed out (idle or max duration); tearing down"
                );
                break;
            }

            if !self.client_rtc.is_alive() || !self.upstream_rtc.is_alive() {
                info!(
                    call_id = self.call_id,
                    client_alive = self.client_rtc.is_alive(),
                    upstream_alive = self.upstream_rtc.is_alive(),
                    "WebRTC bridge peer disconnected"
                );
                break;
            }
        }

        let success = bridge_ended_successfully(
            cancelled,
            upstream_timed_out,
            self.client_rtc.is_alive(),
            self.upstream_rtc.is_alive(),
        );

        self.client_rtc.disconnect();
        self.upstream_rtc.disconnect();
        registry.set_call_state(&self.call_id, ConnectionState::Disconnected);
        debug!(call_id = self.call_id, success, "WebRTC bridge ended");

        success
    }
}

#[derive(Clone, Copy)]
enum Side {
    Client,
    Upstream,
}

impl WebRtcBridge {
    fn rtc(&mut self, side: Side) -> &mut Rtc {
        match side {
            Side::Client => &mut self.client_rtc,
            Side::Upstream => &mut self.upstream_rtc,
        }
    }

    fn candidate_addr(&self, side: Side) -> SocketAddr {
        match side {
            Side::Client => self.client_candidate_addr,
            Side::Upstream => self.upstream_candidate_addr,
        }
    }

    fn socket(&self, side: Side) -> &UdpSocket {
        match side {
            Side::Client => &self.client_socket,
            Side::Upstream => &self.upstream_socket,
        }
    }

    fn side_label(side: Side) -> &'static str {
        match side {
            Side::Client => "client",
            Side::Upstream => "upstream",
        }
    }
}

impl WebRtcBridge {
    /// Returns `true` only when str0m accepted a valid datagram; anything else must not refresh the
    /// idle timeout, or junk traffic could keep a peer "alive".
    fn handle_udp_recv(
        &mut self,
        result: std::io::Result<(usize, SocketAddr)>,
        buf: &[u8],
        side: Side,
    ) -> bool {
        let label = Self::side_label(side);
        let (n, source) = match result {
            Ok(pair) => pair,
            Err(e) => {
                warn!(call_id = self.call_id, error = %e, "{label} UDP recv error");
                return false;
            }
        };

        trace!(call_id = self.call_id, %source, n, "{label} UDP packet");
        let dest = self.candidate_addr(side);
        match Receive::new(Protocol::Udp, source, dest, &buf[..n]) {
            Ok(recv) => {
                let input = Input::Receive(Instant::now(), recv);
                if !self.rtc(side).accepts(&input) {
                    debug!(call_id = self.call_id, %source, n, "{label}_rtc does not accept the datagram");
                    return false;
                }
                match self.rtc(side).handle_input(input) {
                    Ok(()) => true,
                    Err(e) => {
                        warn!(call_id = self.call_id, error = %e, %source, "{label}_rtc rejected input");
                        false
                    }
                }
            }
            Err(e) => {
                debug!(call_id = self.call_id, error = %e, %source, n, "{label} Receive::new failed");
                false
            }
        }
    }

    async fn process_outputs(&mut self, side: Side) -> Option<Instant> {
        loop {
            let output = match side {
                Side::Client => self.client_rtc.poll_output(),
                Side::Upstream => self.upstream_rtc.poll_output(),
            };
            match output {
                Ok(Output::Transmit(t)) => {
                    let label = Self::side_label(side);
                    let dest = t.destination;
                    let len = t.contents.len();
                    trace!(call_id = self.call_id, %dest, len, "{label} Rtc → transmit");
                    if let Err(e) = self.socket(side).send_to(&t.contents, dest).await {
                        warn!(
                            call_id = self.call_id,
                            error = %e,
                            %dest,
                            len,
                            "{label} UDP send failed, tearing down bridge"
                        );
                        self.cancel_token.cancel();
                        return None;
                    }
                }
                Ok(Output::Event(event)) => match side {
                    Side::Client => self.handle_client_event(event),
                    Side::Upstream => self.handle_upstream_event(event),
                },
                Ok(Output::Timeout(t)) => return Some(t),
                Err(e) => {
                    debug!(call_id = self.call_id, error = %e, "poll_output error");
                    return None;
                }
            }
        }
    }
}

impl WebRtcBridge {
    fn handle_client_event(&mut self, event: Event) {
        match event {
            Event::Connected => {
                info!(call_id = self.call_id, "Client peer connected");
            }
            Event::IceConnectionStateChange(state) => {
                info!(call_id = self.call_id, ?state, "Client ICE state");
            }
            Event::ChannelOpen(id, label) => {
                debug!(
                    call_id = self.call_id,
                    ?id,
                    label,
                    "Client data channel opened"
                );
                self.client_channel = Some(id);
                self.flush_pending(Side::Client);
            }
            Event::ChannelData(data) => {
                log_data_channel(&self.call_id, &data, "Client→Upstream");
                if self.upstream_channel_ready {
                    if let Some(ch_id) = self.upstream_channel {
                        if let Some(mut ch) = self.upstream_rtc.channel(ch_id) {
                            let _ = ch.write(data.binary, &data.data);
                        }
                    }
                } else if self.pending_to_upstream.len() >= 1000 {
                    warn!(
                        call_id = self.call_id,
                        "Pending-to-upstream buffer full, dropping message"
                    );
                } else {
                    trace!(
                        call_id = self.call_id,
                        "Buffering client event (upstream channel not open)"
                    );
                    self.pending_to_upstream.push((data.binary, data.data));
                }
            }
            Event::ChannelClose(id) => {
                debug!(call_id = self.call_id, ?id, "Client data channel closed");
                if self.client_channel == Some(id) {
                    self.client_channel = None;
                    self.pending_to_client.clear();
                }
            }
            Event::RtpPacket(pkt) => {
                trace!(call_id = self.call_id, "Client→Upstream RTP");
                self.forward_rtp(&pkt, Side::Upstream);
            }
            Event::MediaAdded(added) => {
                debug!(call_id = self.call_id, mid = ?added.mid, kind = ?added.kind, "Client media added");
            }
            // str0m does not flip `is_alive()` itself on a graceful close, so disconnect the
            // reporting side to make the relay loop's `is_alive()` exit fire; else the call leaks.
            Event::Closed => {
                info!(
                    call_id = self.call_id,
                    "Client peer closed; tearing down bridge"
                );
                self.client_rtc.disconnect();
            }
            _ => {}
        }
    }

    fn handle_upstream_event(&mut self, event: Event) {
        match event {
            Event::Connected => {
                info!(call_id = self.call_id, "Upstream peer connected");
            }
            Event::IceConnectionStateChange(state) => {
                info!(call_id = self.call_id, ?state, "Upstream ICE state");
            }
            Event::ChannelOpen(id, label) => {
                debug!(
                    call_id = self.call_id,
                    ?id,
                    label,
                    "Upstream data channel opened"
                );
                self.upstream_channel = Some(id);
                self.upstream_channel_ready = true;
                self.flush_pending(Side::Upstream);
            }
            Event::ChannelData(data) => {
                let payload = relayed_upstream_payload(&self.call_id, data.binary, data.data);
                if let Some(ch_id) = self.client_channel {
                    if let Some(mut ch) = self.client_rtc.channel(ch_id) {
                        let _ = ch.write(data.binary, &payload);
                    }
                } else if self.pending_to_client.len() >= 1000 {
                    warn!(
                        call_id = self.call_id,
                        "Pending-to-client buffer full, dropping message"
                    );
                } else {
                    trace!(
                        call_id = self.call_id,
                        "Buffering upstream event (client channel not open)"
                    );
                    self.pending_to_client.push((data.binary, payload));
                }
            }
            Event::ChannelClose(id) => {
                debug!(call_id = self.call_id, ?id, "Upstream data channel closed");
                if self.upstream_channel == Some(id) {
                    self.upstream_channel = None;
                    self.upstream_channel_ready = false;
                    self.pending_to_upstream.clear();
                }
            }
            Event::RtpPacket(pkt) => {
                trace!(call_id = self.call_id, "Upstream→Client RTP");
                self.forward_rtp(&pkt, Side::Client);
            }
            Event::MediaAdded(added) => {
                debug!(call_id = self.call_id, mid = ?added.mid, kind = ?added.kind, "Upstream media added");
            }
            // Graceful peer close: disconnect so the relay loop's `is_alive()` exit fires.
            Event::Closed => {
                info!(
                    call_id = self.call_id,
                    "Upstream peer closed; tearing down bridge"
                );
                self.upstream_rtc.disconnect();
            }
            _ => {}
        }
    }

    fn flush_pending(&mut self, target: Side) {
        let (channel, pending, rtc) = match target {
            Side::Client => (
                self.client_channel,
                &mut self.pending_to_client,
                &mut self.client_rtc,
            ),
            Side::Upstream => (
                self.upstream_channel,
                &mut self.pending_to_upstream,
                &mut self.upstream_rtc,
            ),
        };
        let Some(ch_id) = channel else {
            return;
        };
        let pending = std::mem::take(pending);
        if pending.is_empty() {
            return;
        }
        let from = Self::side_label(match target {
            Side::Client => Side::Upstream,
            Side::Upstream => Side::Client,
        });
        let to = Self::side_label(target);
        info!(
            call_id = self.call_id,
            count = pending.len(),
            "Flushing buffered {from} events to {to}"
        );
        if let Some(mut ch) = rtc.channel(ch_id) {
            for (binary, data) in pending {
                let _ = ch.write(binary, &data);
            }
        }
    }

    fn forward_rtp(&mut self, pkt: &RtpPacket, target: Side) {
        let (mid, rtc) = match target {
            Side::Upstream => (self.upstream_audio_mid, &mut self.upstream_rtc),
            Side::Client => (self.client_audio_mid, &mut self.client_rtc),
        };
        let Some(mid) = mid else { return };
        if let Some(tx) = rtc.direct_api().stream_tx_by_mid(mid, None) {
            // `RtpWrite`'s optional fields default off, so marker, ext_vals and nackable are set
            // explicitly.
            tx.write_rtp(
                RtpWrite::new(
                    pkt.header.payload_type,
                    pkt.seq_no,
                    pkt.header.timestamp,
                    pkt.timestamp,
                    pkt.payload.clone(),
                )
                .marker(pkt.header.marker)
                .ext_vals(pkt.header.ext_vals.clone())
                .nackable(true),
            );
        }
    }
}

fn relayed_upstream_payload(call_id: &str, binary: bool, data: Vec<u8>) -> Vec<u8> {
    if binary {
        trace!(call_id, bytes = data.len(), "Upstream→Client binary");
        return data;
    }
    let sanitized = match std::str::from_utf8(&data) {
        Ok(text) => {
            let (event_type, relayed) = proxy::scrub_upstream_text(text);
            log_event_type(call_id, event_type.as_deref(), "Upstream→Client");
            match relayed {
                Cow::Borrowed(_) => None,
                Cow::Owned(sanitized) => Some(sanitized.into_bytes()),
            }
        }
        Err(_) => None,
    };
    sanitized.unwrap_or(data)
}

#[derive(serde::Deserialize)]
struct BorrowedCow<'a>(#[serde(borrow)] Cow<'a, str>);

struct EventTypeVisitor;

impl<'de> serde::de::Visitor<'de> for EventTypeVisitor {
    type Value = Option<Cow<'de, str>>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut found = None;
        while let Some(key) = map.next_key::<BorrowedCow<'de>>()? {
            if key.0 == "type" {
                found = Some(map.next_value::<BorrowedCow<'de>>()?.0);
            } else {
                map.next_value::<serde::de::IgnoredAny>()?;
            }
        }
        Ok(found)
    }
}

fn extract_event_type(text: &str) -> Option<Cow<'_, str>> {
    use serde::Deserializer;
    let mut de = serde_json::Deserializer::from_str(text);
    let found = de.deserialize_map(EventTypeVisitor).ok()?;
    de.end().ok()?;
    found
}

fn log_data_channel(call_id: &str, data: &ChannelData, direction: &str) {
    if data.binary {
        trace!(call_id, bytes = data.data.len(), "{direction} binary");
        return;
    }
    let Ok(text) = std::str::from_utf8(&data.data) else {
        return;
    };

    let et = extract_event_type(text);

    log_event_type(call_id, et.as_deref(), direction);
}

fn log_event_type(call_id: &str, event_type: Option<&str>, direction: &str) {
    let Some(et) = event_type else {
        debug!(call_id, "{direction} (non-JSON or missing type)");
        return;
    };

    match et {
        "input_audio_buffer.append"
        | "response.output_audio.delta"
        | "response.output_text.delta"
        | "response.output_audio_transcript.delta"
        | "response.function_call_arguments.delta" => {
            trace!(call_id, event_type = et, "{direction}");
        }
        "session.created"
        | "session.updated"
        | "response.created"
        | "response.done"
        | "response.function_call_arguments.done"
        | "error" => {
            info!(call_id, event_type = et, "{direction}");
        }
        _ => {
            debug!(call_id, event_type = et, "{direction}");
        }
    }
}

async fn send_sdp_to_upstream(
    client: &reqwest::Client,
    upstream_url: &str,
    auth_header: &str,
    sdp_offer: &str,
    session_config: Option<serde_json::Value>,
    model: &str,
) -> Result<SdpAnswer, BridgeSetupError> {
    let req = client
        .post(upstream_url)
        .header("Authorization", auth_header);

    let resp = if let Some(session) = session_config {
        let form = reqwest::multipart::Form::new()
            .part(
                "sdp",
                reqwest::multipart::Part::text(sdp_offer.to_string())
                    .mime_str("application/sdp")?,
            )
            .part(
                "session",
                reqwest::multipart::Part::text(session.to_string()).mime_str("application/json")?,
            );
        req.multipart(form).send().await?
    } else {
        req.header("Content-Type", "application/sdp")
            .body(sdp_offer.to_string())
            .send()
            .await?
    };

    if !resp.status().is_success() {
        return Err(BridgeSetupError::UpstreamHttp {
            error: upstream_body::read_error(resp, model).await,
        });
    }

    let answer_text = resp.text().await?;
    let Some(answer_text) = sha256_fingerprints_only(&answer_text) else {
        return Err(anyhow::anyhow!("upstream SDP answer names no sha-256 fingerprint").into());
    };
    Ok(SdpAnswer::from_sdp_string(&answer_text)?)
}

/// Drops every DTLS fingerprint line whose hash is not `sha-256` (any case); `None` where no
/// `sha-256` line stands.
pub(crate) fn sha256_fingerprints_only(sdp: &str) -> Option<String> {
    let mut kept = String::with_capacity(sdp.len());
    let mut named = false;
    for line in sdp.split_inclusive('\n') {
        if let Some(rest) = line.strip_prefix("a=fingerprint:") {
            // The hash name runs to the first space, as the parser reads it.
            let hash = rest.split_once(' ').map_or(rest, |(hash, _)| hash);
            if !hash.eq_ignore_ascii_case("sha-256") {
                continue;
            }
            named = true;
        }
        kept.push_str(line);
    }
    named.then_some(kept)
}

fn earliest_timeout(a: Option<Instant>, b: Option<Instant>) -> Instant {
    match (a, b) {
        (Some(a), Some(b)) => a.min(b),
        (Some(t), None) | (None, Some(t)) => t,
        (None, None) => Instant::now() + Duration::from_millis(50),
    }
}

/// Nothing is sent to these addresses; the routing table only picks the outbound interface.
const IPV4_ROUTE_PROBE: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8)), 80);
const IPV6_ROUTE_PROBE: SocketAddr = SocketAddr::new(
    IpAddr::V6(Ipv6Addr::new(0x2001, 0x4860, 0x4860, 0, 0, 0, 0, 0x8888)),
    80,
);

/// A `::` socket is dual-stack on Linux, so a host without an IPv6 route still gets its IPv4
/// address.
async fn resolve_candidate_ip(addr: IpAddr, probe: Option<SocketAddr>) -> anyhow::Result<IpAddr> {
    if !addr.is_unspecified() {
        return Ok(addr);
    }
    let ipv4_probe = probe
        .filter(SocketAddr::is_ipv4)
        .unwrap_or(IPV4_ROUTE_PROBE);
    match addr {
        IpAddr::V4(_) => default_route_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED), ipv4_probe).await,
        IpAddr::V6(_) => {
            let ipv6_probe = probe
                .filter(SocketAddr::is_ipv6)
                .unwrap_or(IPV6_ROUTE_PROBE);
            match default_route_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED), ipv6_probe).await {
                Ok(ip) => Ok(ip),
                Err(ipv6_err) => default_route_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED), ipv4_probe)
                    .await
                    .map_err(|_| ipv6_err),
            }
        }
    }
}

async fn default_route_ip(bind: IpAddr, probe: SocketAddr) -> anyhow::Result<IpAddr> {
    let sock = UdpSocket::bind(SocketAddr::new(bind, 0)).await?;
    sock.connect(probe).await?;
    Ok(sock.local_addr()?.ip())
}

/// `Rtc` exposes no iterator over media sections and mids are small integers as strings, so probing
/// 0..16 stays bounded.
fn find_audio_mid(rtc: &Rtc) -> Option<Mid> {
    (0..16u32).find_map(|i| {
        let mid = Mid::from(i.to_string().as_str());
        rtc.media(mid)
            .filter(|m| m.kind() == MediaKind::Audio)
            .map(|_| mid)
    })
}

async fn stun_gather_srflx(socket: &UdpSocket, stun_server: SocketAddr) -> Option<SocketAddr> {
    let mut req = [0u8; 20];
    req[0..2].copy_from_slice(&0x0001u16.to_be_bytes()); // Binding Request
    req[4..8].copy_from_slice(&0x2112_A442u32.to_be_bytes()); // Magic Cookie

    // The STUN transaction ID is 12 bytes (RFC 5389): the 16-byte UUID, truncated.
    let txn = uuid::Uuid::now_v7();
    req[8..20].copy_from_slice(&txn.as_bytes()[..12]);

    if let Err(e) = socket.send_to(&req, stun_server).await {
        warn!(%stun_server, error = %e, "STUN send failed");
        return None;
    }
    debug!(%stun_server, "STUN Binding Request sent");

    let mut buf = [0u8; 512];
    let (n, from) =
        match tokio::time::timeout(Duration::from_secs(3), socket.recv_from(&mut buf)).await {
            Ok(Ok(pair)) => pair,
            Ok(Err(e)) => {
                warn!(error = %e, "STUN recv error");
                return None;
            }
            Err(_) => {
                warn!(%stun_server, "STUN response timed out (3s)");
                return None;
            }
        };

    let addr = parse_stun_xor_mapped_address(&buf[..n], &req[8..20]);
    if addr.is_some() {
        info!(%from, srflx = ?addr, "STUN srflx discovered");
    } else {
        warn!(%from, n, "STUN response unparsable");
    }
    addr
}

fn parse_stun_xor_mapped_address(resp: &[u8], txn_id: &[u8]) -> Option<SocketAddr> {
    if resp.len() < 20 || resp[0] != 0x01 || resp[1] != 0x01 {
        return None;
    }
    if &resp[8..20] != txn_id {
        return None;
    }

    let msg_len = u16::from_be_bytes([resp[2], resp[3]]) as usize;
    let end = (20 + msg_len).min(resp.len());
    let mut off = 20;

    while off + 4 <= end {
        let attr_type = u16::from_be_bytes([resp[off], resp[off + 1]]);
        let attr_len = u16::from_be_bytes([resp[off + 2], resp[off + 3]]) as usize;
        off += 4;
        if off + attr_len > end {
            break;
        }

        // RFC 5389 §15.2: port is XORed with 0x2112, an IPv4 address with the magic cookie, an IPv6
        // address with the cookie followed by the transaction id.
        if attr_type == 0x0020 && attr_len >= 8 {
            let port = u16::from_be_bytes([resp[off + 2], resp[off + 3]]) ^ 0x2112;
            match resp[off + 1] {
                0x01 => {
                    let ip = Ipv4Addr::new(
                        resp[off + 4] ^ 0x21,
                        resp[off + 5] ^ 0x12,
                        resp[off + 6] ^ 0xA4,
                        resp[off + 7] ^ 0x42,
                    );
                    return Some(SocketAddr::new(IpAddr::V4(ip), port));
                }
                0x02 if attr_len >= 20 && txn_id.len() == 12 => {
                    let key = [0x21, 0x12, 0xA4, 0x42]
                        .into_iter()
                        .chain(txn_id.iter().copied());
                    let mut octets = [0u8; 16];
                    for (octet, (byte, k)) in octets
                        .iter_mut()
                        .zip(resp[off + 4..off + 20].iter().zip(key))
                    {
                        *octet = byte ^ k;
                    }
                    return Some(SocketAddr::new(IpAddr::V6(Ipv6Addr::from(octets)), port));
                }
                _ => {}
            }
        }

        // Attributes are padded to 4-byte boundaries
        off += (attr_len + 3) & !3;
    }
    None
}

#[cfg(test)]
#[path = "../../tests/unit/realtime/webrtc_bridge/tests.rs"]
mod tests;
