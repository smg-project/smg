use std::net::{Ipv4Addr, Ipv6Addr};

use super::*;
use crate::test_support::{
    answering, counting_alloc, http_client,
    realtime_frames::{
        DELTA_FRAME, ERROR_FRAME, PLAIN_ERROR_FRAME, RELAYED_ERROR_FRAME,
        RELAYED_TRANSCRIPTION_FAILED_FRAME, TRANSCRIPTION_FAILED_FRAME,
    },
    RefusedAddress,
};

const TXN: [u8; 12] = [
    0xb7, 0xe7, 0xa7, 0x01, 0xbc, 0x34, 0xd6, 0x86, 0xfa, 0x87, 0xdf, 0xae,
];

fn binding_success(addr: SocketAddr) -> Vec<u8> {
    let cookie = 0x2112_A442u32.to_be_bytes();
    let mut attr = vec![0u8, if addr.is_ipv4() { 0x01 } else { 0x02 }];
    attr.extend_from_slice(&(addr.port() ^ 0x2112).to_be_bytes());
    match addr.ip() {
        IpAddr::V4(ip) => {
            attr.extend(ip.octets().iter().zip(cookie).map(|(o, k)| o ^ k));
        }
        IpAddr::V6(ip) => {
            let key: Vec<u8> = cookie.iter().chain(TXN.iter()).copied().collect();
            attr.extend(ip.octets().iter().zip(key).map(|(o, k)| o ^ k));
        }
    }
    let mut resp = vec![0x01, 0x01];
    resp.extend_from_slice(&((attr.len() + 4) as u16).to_be_bytes());
    resp.extend_from_slice(&cookie);
    resp.extend_from_slice(&TXN);
    resp.extend_from_slice(&0x0020u16.to_be_bytes());
    resp.extend_from_slice(&(attr.len() as u16).to_be_bytes());
    resp.extend(attr);
    resp
}

#[test]
fn xor_mapped_address_decodes_an_ipv4_reflexive_address() {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 7)), 50_000);
    assert_eq!(
        parse_stun_xor_mapped_address(&binding_success(addr), &TXN),
        Some(addr)
    );
}

#[test]
fn xor_mapped_address_decodes_an_ipv6_reflexive_address() {
    let addr = SocketAddr::new(
        IpAddr::V6(Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0xdead, 0xbeef)),
        50_001,
    );
    assert_eq!(
        parse_stun_xor_mapped_address(&binding_success(addr), &TXN),
        Some(addr)
    );
}

#[tokio::test]
async fn an_unspecified_ipv4_bind_takes_the_route_to_the_probe() {
    let probe = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 3478);
    let ip = resolve_candidate_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED), Some(probe))
        .await
        .unwrap();
    assert_eq!(ip, IpAddr::V4(Ipv4Addr::LOCALHOST));
}

#[tokio::test]
async fn an_unspecified_ipv6_bind_takes_the_route_to_the_probe() {
    if std::net::UdpSocket::bind("[::1]:0").is_err() {
        return;
    }
    let probe = SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), 3478);
    let ip = resolve_candidate_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED), Some(probe))
        .await
        .unwrap();
    assert_eq!(ip, IpAddr::V6(Ipv6Addr::LOCALHOST));
}

#[tokio::test]
async fn a_specific_bind_address_is_the_candidate() {
    let ip = IpAddr::V6(Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 7));
    assert_eq!(resolve_candidate_ip(ip, None).await.unwrap(), ip);
}

#[test]
fn a_response_to_another_transaction_is_ignored() {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(203, 0, 113, 7)), 50_000);
    let other = [0u8; 12];
    assert_eq!(
        parse_stun_xor_mapped_address(&binding_success(addr), &other),
        None
    );
}

#[test]
fn idle_beyond_max_triggers_timeout() {
    assert!(bridge_should_time_out(
        Duration::from_secs(1),
        BRIDGE_MAX_IDLE + Duration::from_secs(1)
    ));
}

#[test]
fn session_beyond_max_triggers_timeout() {
    assert!(bridge_should_time_out(
        BRIDGE_MAX_SESSION + Duration::from_secs(1),
        Duration::from_secs(0)
    ));
}

#[test]
fn active_call_within_limits_does_not_time_out() {
    assert!(!bridge_should_time_out(
        Duration::from_secs(600),
        Duration::from_secs(1)
    ));
}

#[test]
fn outcome_classification_matches_who_left() {
    assert!(bridge_ended_successfully(true, true, true, true));
    assert!(bridge_ended_successfully(false, false, false, true));
    assert!(!bridge_ended_successfully(false, false, true, false));
    assert!(!bridge_ended_successfully(false, true, true, true));
    assert!(bridge_ended_successfully(false, false, true, true));
    // client hung up first, even if the upstream had also gone idle → success
    // (a client close must never be recorded as an upstream 502).
    assert!(bridge_ended_successfully(false, true, false, true));
}

#[tokio::test]
async fn a_packet_buffered_before_the_far_channel_opens_keeps_its_bytes() {
    use str0m::channel::ChannelConfig;
    let now = Instant::now();
    let mut client_rtc = RtcConfig::new().build(now);
    let mut upstream_rtc = RtcConfig::new().build(now);
    let client_id = client_rtc
        .direct_api()
        .create_data_channel(ChannelConfig::default());
    let upstream_id = upstream_rtc
        .direct_api()
        .create_data_channel(ChannelConfig::default());
    let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let bind = || UdpSocket::bind(SocketAddr::new(loopback, 0));
    let mut bridge = WebRtcBridge {
        client_rtc,
        client_socket: bind().await.expect("a loopback socket"),
        client_candidate_addr: SocketAddr::new(loopback, 1),
        upstream_rtc,
        upstream_socket: bind().await.expect("a loopback socket"),
        upstream_candidate_addr: SocketAddr::new(loopback, 2),
        client_channel: None,
        upstream_channel: Some(upstream_id),
        upstream_channel_ready: false,
        upstream_audio_mid: None,
        client_audio_mid: None,
        pending_to_client: Vec::new(),
        pending_to_upstream: Vec::new(),
        call_id: "call".to_string(),
        cancel_token: CancellationToken::new(),
    };
    let packet = |id, n: usize| ChannelData {
        id,
        binary: n.is_multiple_of(2),
        data: vec![n as u8; 4096],
    };
    for n in 0..1001 {
        bridge.handle_client_event(Event::ChannelData(packet(client_id, n)));
        bridge.handle_upstream_event(Event::ChannelData(packet(upstream_id, n)));
    }
    for pending in [&bridge.pending_to_upstream, &bridge.pending_to_client] {
        assert_eq!(pending.len(), 1000, "a thousand wait, the next is dropped");
        for (n, (binary, data)) in pending.iter().enumerate() {
            assert_eq!(*binary, n.is_multiple_of(2));
            assert_eq!(data.len(), 4096);
            assert!(data.iter().all(|byte| *byte == n as u8), "packet {n}");
        }
    }
}

#[tokio::test]
async fn a_datagram_the_peer_state_does_not_accept_is_no_activity() {
    let now = Instant::now();
    let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let bind = || UdpSocket::bind(SocketAddr::new(loopback, 0));
    let mut bridge = WebRtcBridge {
        client_rtc: RtcConfig::new().build(now),
        client_socket: bind().await.expect("a loopback socket"),
        client_candidate_addr: SocketAddr::new(loopback, 1),
        upstream_rtc: RtcConfig::new().build(now),
        upstream_socket: bind().await.expect("a loopback socket"),
        upstream_candidate_addr: SocketAddr::new(loopback, 2),
        client_channel: None,
        upstream_channel: None,
        upstream_channel_ready: false,
        upstream_audio_mid: None,
        client_audio_mid: None,
        pending_to_client: Vec::new(),
        pending_to_upstream: Vec::new(),
        call_id: "call".to_string(),
        cancel_token: CancellationToken::new(),
    };
    let source = SocketAddr::new(loopback, 9);
    let datagram = [0x80, 0x00, 0x00];
    for side in [Side::Client, Side::Upstream] {
        let label = WebRtcBridge::side_label(side);
        assert!(
            !bridge.handle_udp_recv(Ok((datagram.len(), source)), &datagram, side),
            "{label}"
        );
    }
}

#[tokio::test]
async fn a_datagram_the_peer_state_accepts_is_activity() {
    let now = Instant::now();
    let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
    let bind = || UdpSocket::bind(SocketAddr::new(loopback, 0));
    let mut bridge = WebRtcBridge {
        client_rtc: RtcConfig::new().build(now),
        client_socket: bind().await.expect("a loopback socket"),
        client_candidate_addr: SocketAddr::new(loopback, 1),
        upstream_rtc: RtcConfig::new().build(now),
        upstream_socket: bind().await.expect("a loopback socket"),
        upstream_candidate_addr: SocketAddr::new(loopback, 2),
        client_channel: None,
        upstream_channel: None,
        upstream_channel_ready: false,
        upstream_audio_mid: None,
        client_audio_mid: None,
        pending_to_client: Vec::new(),
        pending_to_upstream: Vec::new(),
        call_id: "call".to_string(),
        cancel_token: CancellationToken::new(),
    };
    for side in [Side::Client, Side::Upstream] {
        let label = WebRtcBridge::side_label(side);
        let addr = bridge.candidate_addr(side);
        let host = Candidate::host(addr, Protocol::Udp).expect("a candidate");
        let rtc = bridge.rtc(side);
        rtc.add_local_candidate(host.clone());
        let credentials = rtc.direct_api().local_ice_credentials();
        let mut peer = a_loopback_peer(9);
        peer.direct_api().set_remote_ice_credentials(credentials);
        peer.add_remote_candidate(host);
        let check = (0..100)
            .find_map(|_| match peer.poll_output().expect("an output") {
                Output::Transmit(transmit) => Some(transmit),
                Output::Timeout(at) => {
                    peer.handle_input(Input::Timeout(at)).expect("a timeout");
                    None
                }
                Output::Event(_) => None,
            })
            .expect("a connectivity check");
        let datagram = &check.contents[..];
        assert!(
            bridge.handle_udp_recv(Ok((datagram.len(), check.source)), datagram, side),
            "{label}"
        );
    }
}

#[tokio::test]
async fn an_offer_nothing_answers_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}/v1/realtime/calls?key=s3cret", refused.addr());

    let Err(BridgeSetupError::Other(error)) =
        send_sdp_to_upstream(&http_client(), &url, "Bearer k", "v=0", None, "m").await
    else {
        panic!("a failed send");
    };

    let text = error.to_string();
    assert!(!text.contains("s3cret"), "{text}");
    assert!(!text.contains(&refused.addr().to_string()), "{text}");
}

fn a_loopback_peer(port: u16) -> Rtc {
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port);
    let mut peer = RtcConfig::new().build(Instant::now());
    peer.add_local_candidate(Candidate::host(addr, Protocol::Udp).expect("a candidate"));
    peer
}

fn an_audio_offer(port: u16) -> SdpOffer {
    let mut offerer = a_loopback_peer(port);
    let mut api = offerer.sdp_api();
    api.add_media(MediaKind::Audio, Direction::SendRecv, None, None, None);
    let (offer, _pending) = api.apply().expect("an offer");
    offer
}

fn sha1_alone(sdp: &str) -> String {
    let renamed = sdp.replace("a=fingerprint:sha-256 ", "a=fingerprint:sha-1 ");
    assert!(renamed.contains("a=fingerprint:sha-1 "), "{renamed}");
    renamed
}

#[tokio::test]
async fn an_answer_with_no_sha256_fingerprint_fails_the_send() {
    let offer = an_audio_offer(50000);
    let offer_text = offer.to_sdp_string();
    let answer = a_loopback_peer(50001)
        .sdp_api()
        .accept_offer(offer)
        .expect("an answer");
    let answer_text = sha1_alone(&answer.to_sdp_string());
    let upstream = answering(201, Box::leak(answer_text.into_boxed_str()), false).await;
    let url = format!("http://{upstream}/v1/realtime/calls");

    let Err(BridgeSetupError::Other(error)) =
        send_sdp_to_upstream(&http_client(), &url, "Bearer k", &offer_text, None, "m").await
    else {
        panic!("an answer that names sha-1 alone is taken");
    };
    assert_eq!(
        error.to_string(),
        "upstream SDP answer names no sha-256 fingerprint"
    );
}

#[tokio::test]
async fn a_client_offer_with_no_sha256_fingerprint_fails_the_setup() {
    let offer = sha1_alone(&an_audio_offer(50000).to_sdp_string());
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}/v1/realtime/calls", refused.addr());

    let Err(BridgeSetupError::Other(error)) = WebRtcBridge::setup(
        &offer,
        &url,
        "Bearer k",
        None,
        "call".to_string(),
        &http_client(),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        None,
        "m",
    )
    .await
    else {
        panic!("a client offer that names sha-1 alone is taken");
    };
    assert_eq!(
        error.to_string(),
        "client SDP offer names no sha-256 fingerprint"
    );
}

const AUDIO_DELTA_FRAME: &str =
    r#"{ "type" : "response.output_audio.delta", "event_id": "event_5", "delta": "AAAA" }"#;

const BINARY_AUDIO: &[u8] = &[0x00, 0x7f, 0x80, 0xff];

const INVALID_UTF8: &[u8] = &[0xff, 0xfe, 0x80, 0x81];

struct ClientLink {
    bridge: WebRtcBridge,
    client_peer: Rtc,
    upstream_id: ChannelId,
    now: Instant,
    received: Vec<(bool, Vec<u8>)>,
}

impl ClientLink {
    async fn new() -> Self {
        use str0m::channel::ChannelConfig;

        let loopback = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let client_socket = UdpSocket::bind(SocketAddr::new(loopback, 0))
            .await
            .expect("a loopback socket");
        let upstream_socket = UdpSocket::bind(SocketAddr::new(loopback, 0))
            .await
            .expect("a loopback socket");

        let now = Instant::now();
        let client_peer_addr = SocketAddr::new(loopback, 50_010);
        let bridge_client_addr = SocketAddr::new(loopback, 50_011);

        let mut client_peer = RtcConfig::new().set_rtp_mode(true).build(now);
        client_peer.add_local_candidate(
            Candidate::host(client_peer_addr, Protocol::Udp).expect("a client candidate"),
        );
        let mut sdp_api = client_peer.sdp_api();
        let _ = sdp_api.add_channel("oai-events".to_string());
        let (offer, pending) = sdp_api.apply().expect("an SDP offer");

        let mut client_rtc = RtcConfig::new()
            .set_rtp_mode(true)
            .set_ice_lite(true)
            .build(now);
        client_rtc.add_local_candidate(
            Candidate::host(bridge_client_addr, Protocol::Udp).expect("a bridge candidate"),
        );
        let answer = client_rtc
            .sdp_api()
            .accept_offer(offer)
            .expect("an SDP answer");
        client_peer
            .sdp_api()
            .accept_answer(pending, answer)
            .expect("answer accepted");

        let mut upstream_rtc = RtcConfig::new().build(now);
        let upstream_id = upstream_rtc
            .direct_api()
            .create_data_channel(ChannelConfig::default());

        let bridge = WebRtcBridge {
            client_rtc,
            client_socket,
            client_candidate_addr: bridge_client_addr,
            upstream_rtc,
            upstream_socket,
            upstream_candidate_addr: SocketAddr::new(loopback, 50_012),
            client_channel: None,
            upstream_channel: Some(upstream_id),
            upstream_channel_ready: false,
            upstream_audio_mid: None,
            client_audio_mid: None,
            pending_to_client: Vec::new(),
            pending_to_upstream: Vec::new(),
            call_id: "call".to_string(),
            cancel_token: CancellationToken::new(),
        };

        Self {
            bridge,
            client_peer,
            upstream_id,
            now,
            received: Vec::new(),
        }
    }

    fn send_upstream(&mut self, binary: bool, data: &[u8]) {
        self.bridge
            .handle_upstream_event(Event::ChannelData(ChannelData {
                id: self.upstream_id,
                binary,
                data: data.to_vec(),
            }));
    }

    fn pump_until(&mut self, done: impl Fn(&Self) -> bool) {
        for _ in 0..500 {
            let mut moved = false;
            let t_peer = loop {
                match self.client_peer.poll_output().expect("client poll") {
                    Output::Transmit(t) => {
                        moved = true;
                        let recv =
                            Receive::new(Protocol::Udp, t.source, t.destination, &t.contents)
                                .expect("valid datagram");
                        self.bridge
                            .client_rtc
                            .handle_input(Input::Receive(self.now, recv))
                            .expect("bridge accepts datagram");
                    }
                    Output::Event(Event::ChannelData(data)) => {
                        moved = true;
                        self.received.push((data.binary, data.data));
                    }
                    Output::Event(_) => {}
                    Output::Timeout(t) => break t,
                }
            };
            let t_bridge = loop {
                match self.bridge.client_rtc.poll_output().expect("bridge poll") {
                    Output::Transmit(t) => {
                        moved = true;
                        let recv =
                            Receive::new(Protocol::Udp, t.source, t.destination, &t.contents)
                                .expect("valid datagram");
                        self.client_peer
                            .handle_input(Input::Receive(self.now, recv))
                            .expect("client accepts datagram");
                    }
                    Output::Event(event) => {
                        moved = true;
                        self.bridge.handle_client_event(event);
                    }
                    Output::Timeout(t) => break t,
                }
            };
            if done(self) {
                return;
            }
            if !moved {
                self.now = self.now.max(t_peer.min(t_bridge));
                self.client_peer
                    .handle_input(Input::Timeout(self.now))
                    .expect("client timeout");
                self.bridge
                    .client_rtc
                    .handle_input(Input::Timeout(self.now))
                    .expect("bridge timeout");
            }
        }
        assert!(
            done(self),
            "client link did not settle: client_channel={:?}, received={}",
            self.bridge.client_channel,
            self.received.len()
        );
    }
}

fn upstream_test_cases() -> Vec<(bool, &'static [u8], &'static [u8])> {
    vec![
        (
            false,
            ERROR_FRAME.as_bytes(),
            RELAYED_ERROR_FRAME.as_bytes(),
        ),
        (
            false,
            TRANSCRIPTION_FAILED_FRAME.as_bytes(),
            RELAYED_TRANSCRIPTION_FAILED_FRAME.as_bytes(),
        ),
        (
            false,
            PLAIN_ERROR_FRAME.as_bytes(),
            PLAIN_ERROR_FRAME.as_bytes(),
        ),
        (
            false,
            AUDIO_DELTA_FRAME.as_bytes(),
            AUDIO_DELTA_FRAME.as_bytes(),
        ),
        (false, DELTA_FRAME.as_bytes(), DELTA_FRAME.as_bytes()),
        (true, BINARY_AUDIO, BINARY_AUDIO),
        (true, ERROR_FRAME.as_bytes(), ERROR_FRAME.as_bytes()),
        (false, INVALID_UTF8, INVALID_UTF8),
    ]
}

fn assert_relayed_frames(actual: &[(bool, Vec<u8>)], cases: &[(bool, &[u8], &[u8])]) {
    assert_eq!(actual.len(), cases.len(), "frame count");
    for (idx, ((got_bin, got), (exp_bin, _, exp))) in actual.iter().zip(cases).enumerate() {
        assert_eq!(got_bin, exp_bin, "frame {idx} binary flag");
        assert_eq!(
            got.as_slice(),
            *exp,
            "frame {idx}: got {:?}, expected {:?}",
            String::from_utf8_lossy(got),
            String::from_utf8_lossy(exp),
        );
    }
}

#[tokio::test]
async fn upstream_channel_data_scrubs_provider_ids_when_client_channel_is_open() {
    let mut link = ClientLink::new().await;
    link.pump_until(|l| l.bridge.client_channel.is_some());

    let cases = upstream_test_cases();
    for (binary, input, _) in &cases {
        link.send_upstream(*binary, input);
    }
    link.pump_until(|l| l.received.len() == cases.len());
    assert_relayed_frames(&link.received, &cases);
}

#[tokio::test]
async fn upstream_channel_data_scrubs_provider_ids_before_buffering_and_flushes_clean() {
    let mut link = ClientLink::new().await;
    assert!(link.bridge.client_channel.is_none());

    let cases = upstream_test_cases();
    for (binary, input, _) in &cases {
        link.send_upstream(*binary, input);
    }
    assert_relayed_frames(&link.bridge.pending_to_client, &cases);

    link.pump_until(|l| l.received.len() == cases.len());
    assert!(link.bridge.client_channel.is_some());
    assert!(link.bridge.pending_to_client.is_empty());
    assert_relayed_frames(&link.received, &cases);
}

#[tokio::test]
#[tracing_test::traced_test]
async fn dropped_upstream_error_still_logs_event_type_when_buffer_is_full() {
    let mut link = ClientLink::new().await;
    assert!(link.bridge.client_channel.is_none());

    link.bridge.pending_to_client = vec![(true, BINARY_AUDIO.to_vec()); 1000];

    link.send_upstream(false, ERROR_FRAME.as_bytes());
    assert_eq!(link.bridge.pending_to_client.len(), 1000);
    logs_assert(|lines: &[&str]| {
        let error_logged = lines.iter().any(|line| {
            line.contains("Upstream→Client")
                && line.contains("call_id=\"call\"")
                && line.contains("event_type=\"error\"")
        });
        if !error_logged {
            return Err(format!(
                "missing Upstream→Client error log line in {lines:?}"
            ));
        }
        Ok(())
    });
    assert!(logs_contain(
        "Pending-to-client buffer full, dropping message"
    ));
}

fn dummy_channel_id() -> ChannelId {
    RtcConfig::new()
        .build(Instant::now())
        .direct_api()
        .create_data_channel(str0m::channel::ChannelConfig::default())
}

fn text_channel_data(id: ChannelId, payload: &str) -> ChannelData {
    ChannelData {
        id,
        binary: false,
        data: payload.as_bytes().to_vec(),
    }
}

#[test]
fn extract_event_type_avoids_dom_allocations_on_large_audio_frames() {
    use serde::Deserializer;

    let audio = "A".repeat(64 * 1024);
    let type_first = format!(r#"{{"type":"input_audio_buffer.append","audio":"{audio}"}}"#);
    let audio_first = format!(r#"{{"audio":"{audio}","type":"input_audio_buffer.append"}}"#);
    let missing_type = format!(r#"{{"audio":"{audio}"}}"#);

    for (label, payload, expected) in [
        (
            "type_first",
            type_first.as_str(),
            Some("input_audio_buffer.append"),
        ),
        (
            "audio_first",
            audio_first.as_str(),
            Some("input_audio_buffer.append"),
        ),
        ("missing_type", missing_type.as_str(), None),
    ] {
        let calls_before = counting_alloc::calls();
        let bytes_before = counting_alloc::bytes();
        let got = extract_event_type(payload);
        let calls = counting_alloc::calls() - calls_before;
        let bytes = counting_alloc::bytes() - bytes_before;
        assert_eq!(got.as_deref(), expected, "{label}");
        assert!(
            matches!(got, None | Some(Cow::Borrowed(_))),
            "{label}: expected borrowed event type, got {got:?}"
        );
        assert_eq!(
            (calls, bytes),
            (0, 0),
            "{label}: extract_event_type allocated {calls} times ({bytes} bytes)"
        );
    }

    let nested_session = format!(
        r#"{{"type":"session.update","session":{{"instructions":"line1\nline2","tools":[{{"type":"function","name":"lookup"}}],"blob":"{audio}"}}}}"#
    );
    let escaped = format!(r#"{{"type":"custom\u0020event","audio":"{audio}"}}"#);
    let non_string_type = format!(r#"{{"type":123,"audio":"{audio}"}}"#);
    let invalid_json = format!(r#"{{"type":"error","audio":"{audio}""#);

    for (label, payload, expected) in [
        (
            "nested_session",
            nested_session.as_str(),
            Some("session.update"),
        ),
        ("escaped", escaped.as_str(), Some("custom event")),
        ("non_string_type", non_string_type.as_str(), None),
        ("invalid_json", invalid_json.as_str(), None),
    ] {
        let bytes_before = counting_alloc::bytes();
        let got = extract_event_type(payload);
        let bytes = counting_alloc::bytes() - bytes_before;
        assert_eq!(got.as_deref(), expected, "{label}");
        assert!(
            bytes < 256,
            "{label}: must not allocate the 64 KiB payload (allocated {bytes} bytes)"
        );
    }

    assert_eq!(
        extract_event_type(r#"{"type":"first","type":"second"}"#).as_deref(),
        Some("second")
    );
    let err = serde_json::Deserializer::from_str("[]")
        .deserialize_map(EventTypeVisitor)
        .unwrap_err();
    assert!(err.to_string().contains("a JSON object"), "{err}");
}

#[test]
#[tracing_test::traced_test]
fn log_data_channel_preserves_event_type_extraction_across_valid_and_invalid_frames() {
    let id = dummy_channel_id();
    let valid_cases = [
        (
            r#"{"type":"input_audio_buffer.append","audio":"AAAA"}"#,
            "input_audio_buffer.append",
        ),
        (
            r#"{"type":"session.created","session":{}}"#,
            "session.created",
        ),
        (r#"{"audio":"AAAA","type":"error"}"#, "error"),
        (
            r#"{"type":"custom\u0020event","payload":1}"#,
            "custom event",
        ),
        (r#"{"type":"response.cancel"}"#, "response.cancel"),
    ];
    for (payload, expected_type) in valid_cases {
        let frame = text_channel_data(id, payload);
        log_data_channel("call-valid", &frame, "Client→Upstream");
        assert!(
            logs_contain(&format!("event_type=\"{expected_type}\"")),
            "expected log line with event_type={expected_type:?} for payload {payload}"
        );
    }

    let invalid_cases = [
        r#"{"audio":"AAAA"}"#,
        r#"{"type":42}"#,
        r#"{"type":null}"#,
        r#"{"type":["session.created"]}"#,
        r#"["session.created"]"#,
        r#""session.created""#,
        "not-json",
        r#"{"type":"error", broken}"#,
        r#"{"type":"error"} trailing"#,
    ];
    for (idx, payload) in invalid_cases.iter().enumerate() {
        let call_id = format!("call-invalid-{idx}");
        let frame = text_channel_data(id, payload);
        log_data_channel(&call_id, &frame, "Client→Upstream");
        logs_assert(|lines: &[&str]| {
            let found = lines.iter().any(|line| {
                line.contains(&format!("call_id=\"{call_id}\""))
                    && line.contains("Client→Upstream (non-JSON or missing type)")
            });
            if !found {
                return Err(format!(
                    "expected missing-type log for {payload} ({call_id}) in {lines:?}"
                ));
            }
            Ok(())
        });
    }

    let binary = ChannelData {
        id,
        binary: true,
        data: vec![1, 2, 3, 4],
    };
    log_data_channel("call-binary", &binary, "Client→Upstream");
    assert!(logs_contain("Client→Upstream binary"));

    let bad_utf8 = ChannelData {
        id,
        binary: false,
        data: vec![0xff, 0xfe],
    };
    log_data_channel("call-bad-utf8", &bad_utf8, "Client→Upstream");
    assert!(!logs_contain("call_id=\"call-bad-utf8\""));
}
