use std::time::Duration;

use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};

/// Initialize mesh metrics descriptions.
pub fn init_mesh_metrics() {
    describe_gauge!(
        "router_mesh_peer_connections",
        "Open sync streams accepted from each peer"
    );
    describe_counter!(
        "router_mesh_peer_reconnects_total",
        "Total number of peer reconnections"
    );
    describe_counter!("router_mesh_peer_ack_total", "Total number of ACK messages");
    describe_counter!(
        "router_mesh_peer_nack_total",
        "Total number of NACK messages"
    );

    describe_histogram!(
        "router_mesh_sync_round_duration_seconds",
        "Duration of a mesh sync round"
    );
}

/// The gauge counts streams open now, so two overlapping streams from one peer add up; the count
/// drops with this value however its handler ends.
#[must_use = "the stream is counted for as long as this value lives"]
pub struct PeerConnection {
    peer: String,
}

/// Count a sync stream accepted from `peer` as open, until the returned value is dropped.
pub fn peer_connection_opened(peer: &str) -> PeerConnection {
    gauge!("router_mesh_peer_connections",
        "peer" => peer.to_string()
    )
    .increment(1.0);
    PeerConnection {
        peer: peer.to_string(),
    }
}

impl Drop for PeerConnection {
    fn drop(&mut self) {
        gauge!("router_mesh_peer_connections",
            "peer" => self.peer.clone()
        )
        .decrement(1.0);
    }
}

pub fn record_peer_reconnect(peer: &str) {
    counter!("router_mesh_peer_reconnects_total",
        "peer" => peer.to_string()
    )
    .increment(1);
}

pub fn record_ack(peer: &str, success: bool) {
    let status = if success { "success" } else { "failure" };
    counter!("router_mesh_peer_ack_total",
        "peer" => peer.to_string(),
        "status" => status.to_string()
    )
    .increment(1);
}

pub fn record_nack(peer: &str) {
    counter!("router_mesh_peer_nack_total",
        "peer" => peer.to_string()
    )
    .increment(1);
}

pub fn record_sync_round_duration(peer: &str, duration: Duration) {
    histogram!("router_mesh_sync_round_duration_seconds",
        "peer" => peer.to_string()
    )
    .record(duration.as_secs_f64());
}
