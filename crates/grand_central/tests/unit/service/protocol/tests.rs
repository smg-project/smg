//! Check omitted fields against older encodings and added fields against older readers.

use std::fmt::Debug;

use prost::Message;

use super::{PROTOCOL_FLOOR, PROTOCOL_VERSION};
use crate::service::proto::{self, controller_frame::Frame, snapshot_request::Slice, HttpVersion};

#[path = "../../../../build_id.rs"]
mod build_id;

#[test]
fn changing_only_the_policy_interface_changes_the_build_id() {
    use std::{fs, path::Path};

    let built =
        build_id::source_id(Path::new(env!("CARGO_MANIFEST_DIR"))).expect("the crate sources");
    assert_eq!(format!("{built:016x}"), env!("GRAND_CENTRAL_BUILD"));

    let dir = tempfile::tempdir().expect("a source tree");
    let root = dir.path();
    fs::create_dir(root.join("src")).expect("the source directory");
    fs::create_dir(root.join("contracts")).expect("the contracts directory");
    for file in build_id::inputs().chain(["src/lib.rs"]) {
        fs::write(root.join(file), file).expect("a fixed input");
    }
    let interface = root.join("contracts/smg-policy.wit");
    fs::write(&interface, "world first {}").expect("the first interface");
    let first = build_id::source_id(root).expect("the first build");
    fs::write(&interface, "world other {}").expect("a different interface of the same size");
    assert_ne!(first, build_id::source_id(root).expect("the next build"));
}

#[cfg(any(feature = "controller", feature = "follower"))]
#[test]
fn settings_digest_distinguishes_build_protocol_and_each_breaker_setting() {
    use std::time::Duration;

    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    use super::{digest_for, settings_digest, SpecState::Unapplied, BUILD};

    let stock = CircuitBreakerConfig::default();
    let digest = settings_digest(Unapplied, &stock, &[]);
    assert_eq!(digest.len(), 32);
    assert_eq!(
        digest,
        digest_for(BUILD, PROTOCOL_VERSION, Unapplied, &stock, &[])
    );
    assert_ne!(
        digest,
        digest_for("other", PROTOCOL_VERSION, Unapplied, &stock, &[])
    );
    assert_ne!(
        digest,
        digest_for(BUILD, PROTOCOL_FLOOR, Unapplied, &stock, &[])
    );
    for changed in [
        CircuitBreakerConfig {
            failure_threshold: stock.failure_threshold + 1,
            ..stock.clone()
        },
        CircuitBreakerConfig {
            success_threshold: stock.success_threshold + 1,
            ..stock.clone()
        },
        CircuitBreakerConfig {
            timeout_duration: stock.timeout_duration + Duration::from_millis(1),
            ..stock.clone()
        },
        CircuitBreakerConfig {
            window_duration: stock.window_duration + Duration::from_millis(1),
            ..stock
        },
    ] {
        assert_ne!(
            digest,
            settings_digest(Unapplied, &changed, &[]),
            "{changed:?}"
        );
    }
}

#[cfg(any(feature = "controller", feature = "follower"))]
#[test]
fn settings_digest_tells_an_unapplied_spec_from_an_unbound_one() {
    use smg_worker::health::circuit_breaker::CircuitBreakerConfig;

    use super::{settings_digest, SpecState};
    use crate::document::operator::{test_support::RANDOM, Format};

    let stock = CircuitBreakerConfig::default();
    let spec = Format::Yaml
        .read(RANDOM.as_bytes())
        .expect("the fixture reads")
        .digest()
        .expect("a digest");
    let unapplied = settings_digest(SpecState::Unapplied, &stock, &[]);
    let unbound = settings_digest(SpecState::Running(None), &stock, &[]);
    let running = settings_digest(SpecState::Running(Some(spec)), &stock, &[]);
    assert_ne!(unapplied, unbound);
    assert_ne!(unapplied, running);
    assert_ne!(unbound, running);
}

fn crossed<M: Message + Default + PartialEq + Debug>(message: &M) -> Vec<u8> {
    let bytes = message.encode_to_vec();
    let read = M::decode(bytes.as_slice()).expect("the message's own type reads it");
    assert_eq!(&read, message);
    bytes
}

#[test]
fn both_hellos_keep_the_peer_name_with_or_without_a_settings_digest() {
    #[derive(Clone, PartialEq, Message)]
    struct OlderHello {
        #[prost(string, tag = "1")]
        name: String,
    }

    let peer = OlderHello {
        name: "peer".to_owned(),
    };
    let bytes = peer.encode_to_vec();
    let mut gateway = proto::Hello::decode(bytes.as_slice()).expect("a gateway hello");
    let mut replica = proto::ReplicaHello::decode(bytes.as_slice()).expect("a replica hello");
    assert_eq!(gateway.gateway_id, peer.name);
    assert_eq!(replica.replica_id, peer.name);
    assert!(gateway.settings_digest.is_empty());
    assert!(replica.settings_digest.is_empty());

    gateway.settings_digest = vec![1; 32];
    replica.settings_digest = vec![2; 32];
    for bytes in [crossed(&gateway), crossed(&replica)] {
        let read = OlderHello::decode(bytes.as_slice()).expect("old reader");
        assert_eq!(read, peer);
    }
}

/// Only the two fields used here out of protocol 2's nine `DecideRequest` fields.
#[derive(Clone, PartialEq, Message)]
struct OlderRequest {
    #[prost(bytes = "vec", tag = "1")]
    request_id: Vec<u8>,
    #[prost(bool, tag = "5")]
    decode_later: bool,
}

/// A protocol 2 peer still reads sequence and term for an unknown `ControllerFrame` case.
#[derive(Clone, PartialEq, Message)]
struct OlderFrame {
    #[prost(uint64, tag = "1")]
    seq: u64,
    #[prost(uint64, tag = "2")]
    term: u64,
}

/// A `WorkerRow` as such a peer reads one: its first field and its last.
#[derive(Clone, PartialEq, Message)]
struct OlderRow {
    #[prost(fixed64, tag = "1")]
    id: u64,
    #[prost(uint32, optional, tag = "32")]
    drain_settle_secs: Option<u32>,
}

/// A `SnapshotRequest` as such a peer reads one: its last field.
#[derive(Clone, PartialEq, Message)]
struct OlderSnapshotRequest {
    #[prost(uint32, tag = "4")]
    limit: u32,
}

/// The worker and final two protocol 2 `LeaseAssertion` fields.
#[derive(Clone, PartialEq, Message)]
struct OlderAssertion {
    #[prost(fixed64, tag = "3")]
    worker_id: u64,
    #[prost(bool, tag = "5")]
    dispatched: bool,
    #[prost(uint32, tag = "6")]
    age_ms: u32,
}

/// A reader without the worker key still knows the session key and worker ID.
#[derive(Clone, PartialEq, Message)]
struct OlderPin {
    #[prost(fixed64, tag = "1")]
    key: u64,
    #[prost(fixed64, tag = "2")]
    worker_id: u64,
}

#[test]
fn this_build_speaks_protocol_three_and_the_one_before_it() {
    assert_eq!((PROTOCOL_FLOOR, PROTOCOL_VERSION), (2, 3));
}

/// Profile names are bytes. The 256-byte case deliberately uses invalid UTF-8.
#[test]
fn a_frame_states_a_named_profile_and_a_ticket_and_an_older_peer_reads_past_both() {
    let plain = proto::DecideRequest {
        request_id: vec![7],
        decode_later: true,
        ..Default::default()
    };
    let before = OlderRequest {
        request_id: vec![7],
        decode_later: true,
    };
    assert_eq!(crossed(&plain), before.encode_to_vec());

    let stated = proto::DecideRequest {
        named_profile: vec![0xFF; 256],
        ticket: Some(u64::MAX),
        ..plain.clone()
    };
    let bytes = crossed(&stated);
    assert_eq!(OlderRequest::decode(bytes.as_slice()), Ok(before));

    // Zero is a present ticket, distinct from omission.
    let zero = proto::DecideRequest {
        ticket: Some(0),
        ..plain.clone()
    };
    assert_ne!(crossed(&zero), crossed(&plain));
    let read = proto::DecideRequest::decode(crossed(&zero).as_slice()).expect("read");
    assert_eq!(read.ticket, Some(0));
}

/// Ticket order matters. Even an empty list selects the `Turns` case.
#[test]
fn a_frame_tells_turns_and_an_older_peer_reads_its_term_alone() {
    let told = proto::ControllerFrame {
        seq: 9,
        term: 4,
        frame: Some(Frame::Turns(proto::Turns {
            tickets: vec![3, 1, u64::MAX],
        })),
        ..Default::default()
    };
    let bytes = crossed(&told);
    assert_eq!(
        OlderFrame::decode(bytes.as_slice()),
        Ok(OlderFrame { seq: 9, term: 4 })
    );
    let empty = proto::ControllerFrame {
        frame: Some(Frame::Turns(proto::Turns::default())),
        ..told
    };
    let read = proto::ControllerFrame::decode(crossed(&empty).as_slice()).expect("read");
    assert!(matches!(read.frame, Some(Frame::Turns(turns)) if turns.tickets.is_empty()));
}

/// A build before the member reads past it. An empty list still selects the `Hashing` case: it
/// tells a reader that no model has a size of record.
#[test]
fn a_frame_tells_block_sizes_again_and_an_older_peer_reads_its_term_alone() {
    let told = proto::ControllerFrame {
        seq: 9,
        term: 4,
        frame: Some(Frame::Hashing(proto::HashingPush {
            models: vec![proto::ModelHashing {
                model: "model-a".to_owned(),
                block_size: 256,
                kind: proto::HashKind::Token.into(),
                seed_rule: String::new(),
            }],
        })),
        ..Default::default()
    };
    let bytes = crossed(&told);
    assert_eq!(
        OlderFrame::decode(bytes.as_slice()),
        Ok(OlderFrame { seq: 9, term: 4 })
    );
    let empty = proto::ControllerFrame {
        frame: Some(Frame::Hashing(proto::HashingPush::default())),
        ..told
    };
    let read = proto::ControllerFrame::decode(crossed(&empty).as_slice()).expect("read");
    assert!(matches!(read.frame, Some(Frame::Hashing(push)) if push.models.is_empty()));
}

/// Envelope field 8 distinguishes zero gateways from an omitted count even without a member.
#[test]
fn a_frame_states_a_count_of_gateways_and_an_older_peer_reads_past_it() {
    // Keep sequence, term and count below 128 so each varint fits in one byte.
    let plain = proto::ControllerFrame {
        seq: 9,
        term: 4,
        ..Default::default()
    };
    let before = OlderFrame { seq: 9, term: 4 };
    assert_eq!(crossed(&plain), before.encode_to_vec());
    assert_eq!(plain.gateways, None, "the frame of a build before the word");

    for stated in [3_u8, 0] {
        let counted = proto::ControllerFrame {
            gateways: Some(u32::from(stated)),
            ..plain.clone()
        };
        let bytes = crossed(&counted);
        // Six bytes: a key and a number each for the frame's three words.
        assert_eq!(bytes, [1 << 3, 9, 2 << 3, 4, 8 << 3, stated]);
        assert_eq!(OlderFrame::decode(bytes.as_slice()), Ok(before.clone()));
        let read = proto::ControllerFrame::decode(bytes.as_slice()).expect("read");
        assert_eq!((read.gateways, read.frame), (Some(u32::from(stated)), None));
    }

    let welcome = proto::ControllerFrame {
        frame: Some(Frame::Welcome(proto::Welcome {
            grace_period_ms: 10_000,
            ..Default::default()
        })),
        ..plain
    };
    let among = proto::ControllerFrame {
        gateways: Some(3),
        ..welcome.clone()
    };
    let mut older = crossed(&welcome);
    // The key of field 8 as a varint, and the count.
    older.extend([8 << 3, 3]);
    assert_eq!(crossed(&among), older);
}

/// The row retains an unknown HTTP version's number. Its typed accessor returns `Unspecified`.
#[test]
fn a_row_states_a_wire_number_and_an_http_version_and_an_older_peer_reads_past_both() {
    let plain = proto::WorkerRow {
        id: 11,
        drain_settle_secs: Some(0),
        ..Default::default()
    };
    let before = OlderRow {
        id: 11,
        drain_settle_secs: Some(0),
    };
    assert_eq!(crossed(&plain), before.encode_to_vec());

    for version in [HttpVersion::Http11, HttpVersion::Http2] {
        let stated = proto::WorkerRow {
            wire_number: 1 << 24,
            http_version: version.into(),
            ..plain.clone()
        };
        let bytes = crossed(&stated);
        let read = proto::WorkerRow::decode(bytes.as_slice()).expect("read");
        assert_eq!((read.wire_number, read.http_version()), (1 << 24, version));
        assert_eq!(OlderRow::decode(bytes.as_slice()), Ok(before.clone()));
    }
    assert_eq!(
        (HttpVersion::Http11 as i32, HttpVersion::Http2 as i32),
        (1, 2)
    );
    let unnamed = proto::WorkerRow {
        http_version: 9,
        ..plain
    };
    let read = proto::WorkerRow::decode(crossed(&unnamed).as_slice()).expect("read");
    assert_eq!(
        (read.http_version, read.http_version()),
        (9, HttpVersion::Unspecified)
    );
}

/// Session keys are packed, eight bytes each.
#[test]
fn a_snapshot_request_states_its_session_keys_and_an_older_peer_reads_past_them() {
    let keys: Vec<u64> = (1..=128_u64)
        .map(|key| key.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    let stated = proto::SnapshotRequest {
        slices: vec![Slice::Sessions.into()],
        limit: 8,
        session_keys: keys.clone(),
        ..Default::default()
    };
    let bytes = crossed(&stated);
    let bare = proto::SnapshotRequest {
        session_keys: Vec::new(),
        ..stated
    };
    // The field's tag, the length of two bytes, and the keys.
    assert_eq!(bytes.len(), bare.encoded_len() + 1 + 2 + 128 * 8);
    let read = proto::SnapshotRequest::decode(bytes.as_slice()).expect("read");
    assert_eq!(read.session_keys, keys);
    assert_eq!(
        OlderSnapshotRequest::decode(bytes.as_slice()),
        Ok(OlderSnapshotRequest { limit: 8 })
    );
}

#[test]
fn an_assertion_states_a_chosen_side_and_an_older_peer_reads_past_it() {
    let plain = proto::LeaseAssertion {
        worker_id: 5,
        dispatched: false,
        age_ms: 40,
        ..Default::default()
    };
    let before = OlderAssertion {
        worker_id: 5,
        dispatched: false,
        age_ms: 40,
    };
    assert_eq!(crossed(&plain), before.encode_to_vec());
    let stated = proto::LeaseAssertion {
        chosen: true,
        ..plain
    };
    let bytes = crossed(&stated);
    assert_eq!(OlderAssertion::decode(bytes.as_slice()), Ok(before));
    let page = proto::HelloPage {
        leases: vec![stated],
        last: true,
        ..Default::default()
    };
    let read = proto::HelloPage::decode(crossed(&page).as_slice()).expect("read");
    assert!(read.leases.first().is_some_and(|lease| lease.chosen) && read.last);
}

/// Each nonzero worker key costs nine bytes in lease field 8 or pin field 6.
#[test]
fn a_pages_rows_state_their_workers_key_and_an_older_peer_reads_past_it() {
    // A fixed64 field's tag: its number, and the wire type 1.
    let tag = |field: u8| field << 3 | 1;
    let plain = proto::LeaseAssertion {
        worker_id: 5,
        dispatched: true,
        age_ms: 40,
        ..Default::default()
    };
    let before = OlderAssertion {
        worker_id: 5,
        dispatched: true,
        age_ms: 40,
    };
    assert_eq!(crossed(&plain), before.encode_to_vec());
    let stated = proto::LeaseAssertion {
        worker_key: u64::MAX,
        ..plain
    };
    let bytes = crossed(&stated);
    assert_eq!(bytes.len(), before.encoded_len() + 9);
    assert_eq!(bytes[bytes.len() - 9], tag(8));
    assert_eq!(OlderAssertion::decode(bytes.as_slice()), Ok(before));

    let plain = proto::Pin {
        key: 41,
        worker_id: 5,
        ..Default::default()
    };
    let before = OlderPin {
        key: 41,
        worker_id: 5,
    };
    assert_eq!(crossed(&plain), before.encode_to_vec());
    let stated = proto::Pin {
        worker_key: 1,
        ..plain
    };
    let bytes = crossed(&stated);
    assert_eq!(bytes.len(), before.encoded_len() + 9);
    assert_eq!(bytes[bytes.len() - 9], tag(6));
    assert_eq!(OlderPin::decode(bytes.as_slice()), Ok(before));
}
