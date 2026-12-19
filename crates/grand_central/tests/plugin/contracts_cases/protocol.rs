//! The gRPC protocol's side of the wire contracts. Each message of the table
//! below carries its record's fields in the crate's order, less the host's
//! fields the table names and with the wire's own among them. The cases pin
//! the fields, numbers and names they list in the two files. Two cases read
//! the plugin's file as text: four phrases of the lease id's bounds stand in
//! it, and so do the values this crate makes for the session's example, the
//! formula's constants and the example's inputs.

use prost_types::{
    field_descriptor_proto::{Label, Type},
    DescriptorProto, FileDescriptorProto,
};
use smg_grand_central::{
    document::PolicySpec,
    engine::{fingerprint, Identity, Phase, RequestFacts},
    mirrored,
};

use crate::{
    affinity_record, candidate_record, compile_protocol, constraints_record, contracts_dir,
    enum_mirrors, file, health_record, kebab_case, lease_record, load_row_record, media_record,
    message, outcome_record, pair_record, pool_record, queue_record, request_record, shed_reasons,
    shed_record, strings, target_record, trace_record, zone_record, CONTROLLER_PROTO, PACKAGE,
    PLUGIN_PROTO,
};

/// How a message of the protocol relates to the record it mirrors.
struct ProtoMirror {
    message: &'static str,
    /// The record's fields, in the crate's order.
    record: &'static [&'static str],
    /// Record fields the wire does not carry: a host instant, a host-local
    /// position, the in-process length of a fixed array, the trace the wire
    /// hoists into `Decision`, whether a report counts resident tokens, a
    /// fingerprint the host carries of a name the wire carries, the place
    /// of a row's engine among the engines of its host's list, the amount
    /// that a limit's refusal names, the side of a pair a refusal names.
    host_only: &'static [&'static str],
    /// Wire fields outside the record, in the wire's order: an event's key
    /// before it, controller facts, a wire-only input, the observability
    /// record's fields after it, and the fields of a record the crate keeps
    /// beside this one (a candidate's affinity facts).
    wire_only: &'static [&'static str],
    /// Every wire field in number order with its scalar kind.
    wire: &'static [(&'static str, Type)],
    /// The `repeated` fields among them.
    repeated: &'static [&'static str],
    /// The proto3 `optional` fields among them: explicit presence, the
    /// crate's `Option`.
    optional: &'static [&'static str],
}

fn proto_mirrors() -> Vec<ProtoMirror> {
    vec![
        ProtoMirror {
            message: "LoadRow",
            record: load_row_record(),
            host_only: &["resident_counted", "queue_complete"],
            wire_only: &[],
            wire: &[
                ("running", Type::Uint32),
                ("queued", Type::Uint32),
                ("waiting_uncached_tokens", Type::Uint32),
                ("kv_usage_permille", Type::Uint32),
                ("active_kv_permille", Type::Uint32),
                ("live_rate", Type::Uint32),
                ("resident_tokens", Type::Uint32),
                ("report_age_ms", Type::Uint32),
                ("source", Type::Enum),
                ("max_running", Type::Uint32),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "MediaCounts",
            record: media_record(),
            host_only: &[],
            wire_only: &[],
            wire: &[
                ("images", Type::Uint32),
                ("audio", Type::Uint32),
                ("video", Type::Uint32),
                ("bytes", Type::Uint32),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Candidate",
            record: candidate_record(),
            host_only: &[
                "position",
                "load_sampled_at_micros",
                "engine",
                "decode_slot",
            ],
            wire_only: affinity_record(),
            wire: &[
                ("id", Type::Fixed64),
                ("role", Type::Enum),
                ("dp_rank", Type::Uint32),
                ("dp_size", Type::Uint32),
                ("health", Type::Uint32),
                ("wire_modes", Type::Uint32),
                ("engine_kind", Type::Uint32),
                ("connector", Type::Uint32),
                ("in_flight", Type::Uint32),
                ("load", Type::Message),
                ("overlap_blocks", Type::Uint32),
                ("predicted_blocks", Type::Uint32),
                ("session_hit", Type::Bool),
                ("session_in_flight", Type::Uint32),
                ("pair_class", Type::Uint32),
                ("has_capacity", Type::Bool),
                ("has_room", Type::Bool),
                ("admitted_age_ms", Type::Uint32),
                ("indexed_growth", Type::Uint32),
                ("zone", Type::Uint32),
                ("labels", Type::Fixed64),
                ("ec_compatible", Type::Bool),
                ("vision", Type::Bool),
                ("host_local", Type::Bool),
                ("active_sessions", Type::Uint32),
                ("key", Type::Uint32),
                ("indexed_blocks", Type::Uint32),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "RequestFacts",
            record: request_record(),
            // The affinity column rides the request in the crate; the wire
            // carries each entry in its candidate.
            host_only: &[
                "prompt_chars",
                "prompt_bytes",
                "now_micros",
                "session_counted",
                "affinity",
                "named",
                "model_fingerprint",
                "signal_cells",
                "ring",
                "decode_ring_positions",
                "held_blocks",
                "decode_kv",
            ],
            wire_only: &["prompt_text"],
            wire: &[
                ("model", Type::String),
                ("namespace_seed", Type::Fixed64),
                ("tenant", Type::Message),
                ("priority", Type::Sint32),
                ("streaming", Type::Bool),
                ("max_output_tokens", Type::Uint32),
                ("prompt_tokens", Type::Uint32),
                ("block_hashes", Type::Fixed64),
                ("hash_kind", Type::Enum),
                ("session_key", Type::Message),
                ("phase", Type::Enum),
                ("attempt", Type::Uint32),
                ("tried", Type::Fixed64),
                ("budget_micros", Type::Uint32),
                ("headers", Type::Message),
                ("media", Type::Message),
                ("seed", Type::Fixed64),
                ("prompt_text", Type::Bytes),
                ("block_size", Type::Uint32),
                ("client_key", Type::Fixed64),
                ("session_key_from_rid", Type::Bool),
                ("ring_positions", Type::Fixed64),
            ],
            repeated: &["block_hashes", "tried", "headers", "ring_positions"],
            optional: &[],
        },
        ProtoMirror {
            message: "Constraints",
            record: constraints_record(),
            host_only: &[
                "decode_later",
                "counted_on_decode",
                "demands",
                "stalled",
                "held",
                "places",
                "target_worker",
                "counted",
            ],
            wire_only: &[],
            wire: &[
                ("excluded", Type::Fixed64),
                ("wire_modes", Type::Uint32),
                ("overload_lifted", Type::Bool),
                ("subset_hint", Type::Uint32),
            ],
            repeated: &["excluded"],
            optional: &["subset_hint"],
        },
        ProtoMirror {
            message: "PoolFacts",
            record: pool_record(),
            host_only: &["reach", "reported", "engines", "word", "places"],
            wire_only: &[],
            wire: &[
                ("pool_size", Type::Uint32),
                ("membership_epoch", Type::Uint64),
                ("ring_epoch", Type::Uint64),
                ("regime", Type::Enum),
                ("generation", Type::Uint64),
                ("zones", Type::Message),
            ],
            repeated: &["zones"],
            optional: &[],
        },
        ProtoMirror {
            message: "ZoneCapacity",
            record: zone_record(),
            host_only: &[],
            wire_only: &[],
            wire: &[
                ("zone", Type::Uint32),
                ("healthy", Type::Uint32),
                ("total", Type::Uint32),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Target",
            record: target_record(),
            host_only: &["position"],
            wire_only: &[],
            wire: &[
                ("id", Type::Fixed64),
                ("dp_rank", Type::Uint32),
                ("pair", Type::Message),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Pair",
            record: pair_record(),
            host_only: &["decode_position", "decode_verdict", "decode_placing"],
            wire_only: &[],
            wire: &[
                ("decode_id", Type::Fixed64),
                ("decode_dp_rank", Type::Uint32),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Shed",
            record: shed_record(),
            host_only: &["side", "trace"],
            wire_only: &[],
            wire: &[
                ("reason", Type::Enum),
                ("emptied_by", Type::String),
                ("retry_after_secs", Type::Uint32),
                ("wait_allowed", Type::Bool),
                ("amount", Type::Enum),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Queue",
            record: queue_record(),
            host_only: &["trace"],
            wire_only: &[],
            wire: &[("ticket", Type::Fixed64), ("max_wait_micros", Type::Uint32)],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Trace",
            record: trace_record(),
            host_only: &["top_len"],
            wire_only: &[
                "plan",
                "drops",
                "picker",
                "shadow_pick",
                "fallback",
                "affinity_source",
                // The record reads it from its count ([`Trace::drew_first`]).
                "drew_first",
                // The record marks this in `profile` ([`Trace::made_under`]).
                "no_profile",
            ],
            wire: &[
                ("profile", Type::Uint32),
                ("survivors", Type::Uint32),
                ("top", Type::Message),
                ("seed", Type::Fixed64),
                ("generation", Type::Uint64),
                ("plan", Type::Uint32),
                ("drops", Type::Message),
                ("picker", Type::Uint32),
                ("shadow_pick", Type::Fixed64),
                ("fallback", Type::Bool),
                ("affinity_source", Type::Enum),
                ("drew_first", Type::Bool),
                ("lifted", Type::Enum),
                ("no_profile", Type::Bool),
            ],
            repeated: &["top", "drops"],
            optional: &["survivors"],
        },
        ProtoMirror {
            message: "Lease",
            record: lease_record(),
            host_only: &[
                "booked",
                "session_verdict",
                "issued_micros",
                "chars",
                "bytes",
            ],
            wire_only: &["term", "dispatch_ttl_ms", "origin"],
            wire: &[
                ("id", Type::Fixed64),
                ("kind", Type::Enum),
                ("side", Type::Enum),
                ("target_index", Type::Uint32),
                ("generation", Type::Uint64),
                ("session_key", Type::Fixed64),
                ("tokens", Type::Uint32),
                ("term", Type::Uint64),
                ("dispatch_ttl_ms", Type::Uint32),
                ("origin", Type::Enum),
            ],
            repeated: &[],
            optional: &[],
        },
        ProtoMirror {
            message: "Completed",
            record: outcome_record(),
            host_only: &[],
            wire_only: &["lease_id"],
            wire: &[
                ("lease_id", Type::Fixed64),
                ("side", Type::Enum),
                ("served", Type::Fixed64),
                ("status", Type::Uint32),
                ("class", Type::Enum),
                ("ttft_micros", Type::Uint32),
                ("tokens_in", Type::Uint32),
                ("tokens_out", Type::Uint32),
                ("duration_micros", Type::Uint32),
                ("tokens_cached", Type::Uint32),
            ],
            repeated: &[],
            optional: &[],
        },
    ]
}

#[test]
fn least_cost_term_names_match_the_plugin_contract_fields() {
    let set = compile_protocol().expect("the protocol compiles");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin contract");
    for (prefix, record, terms) in [
        (
            "load",
            "LoadRow",
            &[
                "running",
                "queued",
                "waiting_uncached_tokens",
                "kv_usage_permille",
                "active_kv_permille",
                "resident_tokens",
            ][..],
        ),
        ("candidate", "Candidate", &["in_flight"][..]),
    ] {
        let record = message(plugin, record).expect("the term's record");
        for field in terms {
            assert!(
                record.field.iter().any(|f| f.name() == *field),
                "{prefix}.{field}"
            );
            let profile = serde_yaml::from_str(&format!(
                "score: [{{least-cost: {{terms: {{{prefix}.{field}: 7}}, unreported: missing-as-zero}}}}]\npick: best"
            )).expect("a profile with one term");
            let spec = PolicySpec::new([("p".to_string(), profile)].into());
            spec.validate()
                .unwrap_or_else(|err| panic!("{prefix}.{field}: {err}"));
        }
    }
}

/// The fields of a message in number order: name, number, kind, repeated,
/// proto3 optional.
fn fields(message: &DescriptorProto) -> Vec<(String, i32, Type, bool, bool)> {
    let mut fields: Vec<_> = message
        .field
        .iter()
        .map(|field| {
            (
                field.name().to_owned(),
                field.number(),
                field.r#type(),
                field.label() == Label::Repeated,
                field.proto3_optional(),
            )
        })
        .collect();
    fields.sort_by_key(|(_, number, _, _, _)| *number);
    fields
}

/// The values of a top-level enum (`Role`) or a nested one (`Completed.Class`).
fn enum_values(file: &FileDescriptorProto, path: &str) -> Option<Vec<(String, i32)>> {
    let found = match path.split_once('.') {
        None => file.enum_type.iter().find(|e| e.name() == path)?,
        Some((owner, nested)) => message(file, owner)?
            .enum_type
            .iter()
            .find(|e| e.name() == nested)?,
    };
    Some(
        found
            .value
            .iter()
            .map(|v| (v.name().to_owned(), v.number()))
            .collect(),
    )
}

/// `BreakerOpen` to `BREAKER_OPEN`.
fn screaming_case(camel: &str) -> String {
    kebab_case(camel).replace('-', "_").to_ascii_uppercase()
}

/// The proto enum a crate enum mirrors: `PREFIX_UNSPECIFIED = 0`, then the
/// crate's variants in order, numbered from 1.
fn proto_enum(prefix: &str, cases: &[&str]) -> Vec<(String, i32)> {
    let mut values = vec![(format!("{prefix}_UNSPECIFIED"), 0)];
    for (i, case) in cases.iter().enumerate() {
        let number = i32::try_from(i + 1).unwrap_or(i32::MAX);
        values.push((format!("{prefix}_{}", screaming_case(case)), number));
    }
    values
}

#[test]
fn the_protocol_compiles_and_mirrors_the_engine_record() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    assert_eq!(plugin.package(), PACKAGE);
    assert_eq!(controller.package(), PACKAGE);
    assert_eq!(
        controller.dependency,
        strings(&[PLUGIN_PROTO]),
        "the controller protocol imports the plugin vocabulary alone"
    );

    for mirror in proto_mirrors() {
        let message_name = mirror.message;
        // The wire table is the crate's record, less the host's fields.
        let table: Vec<&str> = mirror
            .wire
            .iter()
            .map(|(name, _)| *name)
            .filter(|name| !mirror.wire_only.contains(name))
            .collect();
        let record: Vec<&str> = mirror
            .record
            .iter()
            .copied()
            .filter(|name| !mirror.host_only.contains(name))
            .collect();
        assert_eq!(
            table, record,
            "{message_name}: the wire table is not the crate's record"
        );
        // The wire's own fields are in the table, in the order listed: a
        // record the wire carries inside this one keeps its field order.
        let outside: Vec<&str> = mirror
            .wire
            .iter()
            .map(|(name, _)| *name)
            .filter(|name| mirror.wire_only.contains(name))
            .collect();
        assert_eq!(
            outside, mirror.wire_only,
            "{message_name}: the wire's own fields are not in the table in their order"
        );
        // The compiled message is the wire table, numbered 1..=n in order.
        let compiled = message(plugin, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {PLUGIN_PROTO}"));
        let expected: Vec<(String, i32, Type, bool, bool)> = mirror
            .wire
            .iter()
            .enumerate()
            .map(|(i, (name, ty))| {
                let number = i32::try_from(i + 1).expect("a field number fits");
                (
                    (*name).to_owned(),
                    number,
                    *ty,
                    mirror.repeated.contains(name),
                    mirror.optional.contains(name),
                )
            })
            .collect();
        assert_eq!(
            fields(compiled),
            expected,
            "{message_name}: the fields differ from the record"
        );
    }

    for (proto_name, prefix, _, cases) in enum_mirrors() {
        let found = enum_values(plugin, proto_name)
            .unwrap_or_else(|| panic!("enum {proto_name} is missing from {PLUGIN_PROTO}"));
        assert_eq!(found, proto_enum(prefix, cases), "enum {proto_name}");
    }
    let found = enum_values(plugin, "ShedReason").expect("ShedReason is an enum");
    assert_eq!(found, proto_enum("SHED_REASON", shed_reasons()));
    // The amounts of a limit have a proto enum and no WIT counterpart, as
    // the shed reasons. The enum is marked non-exhaustive, so its list is
    // the library's.
    let found = enum_values(plugin, "LimitAmount").expect("LimitAmount is an enum");
    assert_eq!(found, proto_enum("LIMIT_AMOUNT", mirrored::limit_amount()));
    // The lifted veto: the mark's variants in order, numbered from zero.
    // Its zero is none, a case, on purpose: the enum's comment says why.
    let found = enum_values(plugin, "LiftedVeto").expect("LiftedVeto is an enum");
    let expected: Vec<(String, i32)> = mirrored::lifted_veto()
        .iter()
        .enumerate()
        .map(|(i, case)| {
            let number = i32::try_from(i).unwrap_or(i32::MAX);
            (format!("LIFTED_VETO_{}", screaming_case(case)), number)
        })
        .collect();
    assert_eq!(
        found, expected,
        "the lifted vetoes are the mark's, from none"
    );
    // The health bits: the record's flags in order, one bit each.
    let found = enum_values(plugin, "HealthFlag").expect("HealthFlag is an enum");
    let mut expected = vec![("HEALTH_FLAG_UNSPECIFIED".to_owned(), 0)];
    for (i, flag) in health_record().iter().enumerate() {
        expected.push((format!("HEALTH_FLAG_{}", screaming_case(flag)), 1 << i));
    }
    assert_eq!(
        found, expected,
        "the health flags are the record's, one bit each"
    );
    let found = enum_values(plugin, "WireMode").expect("WireMode is an enum");
    assert_eq!(
        found,
        [
            ("WIRE_MODE_UNSPECIFIED", 0),
            ("WIRE_MODE_HTTP", 1),
            ("WIRE_MODE_GRPC", 2),
            ("WIRE_MODE_ZMQ", 4)
        ]
        .map(|(name, number)| (name.to_owned(), number))
    );
}

/// The resume fields a watcher hands back: `WorkerEvent.seq` is the
/// replication log position and `term` the term it was written under,
/// `WatchWorkersRequest` carries both back, and `SnapshotRequired` names the
/// oldest position the log still holds.
type ResumeField = (&'static str, i32, Type);

const RESUME_FIELDS: &[(&str, &[ResumeField])] = &[
    (
        "WatchWorkersRequest",
        &[
            ("models", 1, Type::String),
            ("resume_seq", 2, Type::Uint64),
            ("with_needs", 3, Type::Bool),
            ("resume_term", 4, Type::Uint64),
        ],
    ),
    (
        "WorkerEvent",
        &[
            ("seq", 1, Type::Uint64),
            ("membership_epoch", 2, Type::Uint64),
            ("term", 11, Type::Uint64),
        ],
    ),
    ("SnapshotRequired", &[("oldest_seq", 1, Type::Uint64)]),
];

#[test]
fn the_watch_workers_resume_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    for (message_name, expected) in RESUME_FIELDS {
        let compiled = message(controller, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {CONTROLLER_PROTO}"));
        let found: Vec<(String, i32, Type)> = fields(compiled)
            .into_iter()
            .filter(|(name, _, _, _, _)| {
                expected
                    .iter()
                    .any(|(pinned, _, _)| *pinned == name.as_str())
            })
            .map(|(name, number, kind, _, _)| (name, number, kind))
            .collect();
        let expected: Vec<(String, i32, Type)> = expected
            .iter()
            .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind))
            .collect();
        assert_eq!(found, expected, "{message_name}: a resume field moved");
    }
}

/// What a gateway says to ask a pair's decode after its prefill, by name
/// and number: the word on the pair's first request, and the lease whose
/// decode side a later request asks.
const DECODE_CALL_FIELDS: &[ResumeField] = &[
    ("decode_later", 5, Type::Bool),
    ("decode_of", 6, Type::Fixed64),
];

/// Why a decode call is refused, by name and number.
const DECODE_CALL_REASONS: &[(&str, i32)] = &[
    ("REASON_DECODE_NO_LEASE", 5),
    ("REASON_DECODE_NOT_CHOSEN", 6),
    ("REASON_DECODE_PREFILL_NOT_HELD", 7),
    ("REASON_DECODE_STANDS", 8),
];

#[test]
fn the_decode_call_fields_and_reasons_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let request = message(controller, "DecideRequest").expect("the request is a message");
    let pinned = |name: &str| {
        DECODE_CALL_FIELDS
            .iter()
            .any(|(field, _, _)| *field == name)
    };
    let found: Vec<(String, i32, Type, bool)> = fields(request)
        .into_iter()
        .filter(|(name, _, _, _, _)| pinned(name))
        .map(|(name, number, kind, _, optional)| (name, number, kind, optional))
        .collect();
    // The lease's id is optional: its presence tells a call from a pair's
    // first request.
    let expected: Vec<(String, i32, Type, bool)> = DECODE_CALL_FIELDS
        .iter()
        .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind, *name == "decode_of"))
        .collect();
    assert_eq!(found, expected, "a decode call's field moved");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    let reasons = enum_values(plugin, "Busy.Reason").expect("the reasons are an enum");
    for (name, number) in DECODE_CALL_REASONS {
        let reason = ((*name).to_owned(), *number);
        assert!(reasons.contains(&reason), "{name} moved");
    }
}

/// The number a request names its worker by, by name and number. The field
/// is optional: its absence says the request names no worker, so the frame
/// of a host older than the field is decided as it was.
#[test]
fn the_named_worker_field_is_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let request = message(controller, "DecideRequest").expect("the request is a message");
    let found: Vec<(String, i32, Type, bool)> = fields(request)
        .into_iter()
        .filter(|(name, _, _, _, _)| name == "named_worker")
        .map(|(name, number, kind, _, optional)| (name, number, kind, optional))
        .collect();
    let pinned = ("named_worker".to_owned(), 8, Type::Uint32, true);
    assert_eq!(found, [pinned], "the named worker's field moved");
}

/// The count of gateways a controller's frame states, by name and number.
/// It stands on the frame's envelope, in no member of the frame, so a
/// frame with no member states it too. The field is optional: its absence
/// says the frame's controller states no count, as a build before the
/// field does, and a stated 0 says that it holds none yet.
#[test]
fn the_frames_count_of_gateways_is_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let frame = message(controller, "ControllerFrame").expect("the frame is a message");
    let found: Vec<(String, i32, Type, bool, bool)> = fields(frame)
        .into_iter()
        .filter(|(name, _, _, _, _)| name == "gateways")
        .collect();
    let pinned = ("gateways".to_owned(), 8, Type::Uint32, false, true);
    assert_eq!(found, [pinned], "the count's field moved");
    // The frame's members stand in the `oneof` of that name. An optional
    // field's presence is a `oneof` of its own, which holds it alone.
    let members = frame
        .oneof_decl
        .iter()
        .position(|decl| decl.name() == "frame")
        .expect("the frame's members stand in a oneof");
    let member = frame.field.iter().any(|field| {
        let within = field
            .oneof_index
            .and_then(|index| usize::try_from(index).ok());
        field.name() == "gateways" && within == Some(members)
    });
    assert!(!member, "the count stands on the envelope");
}

/// The member by which a controller tells the block sizes of record again
/// behind its `Welcome`, by name and number, and its message's one field:
/// the list a `Welcome` states in `hashing`, of the same entries.
#[test]
fn the_frames_block_sizes_told_again_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let frame = message(controller, "ControllerFrame").expect("the frame is a message");
    let member = frame.field.iter().find(|field| field.name() == "hashing");
    let member = member.expect("the frame states the member");
    assert_eq!(
        (member.number(), member.type_name()),
        (9, ".smg.policy.v1.HashingPush"),
        "the member moved"
    );
    let push = message(controller, "HashingPush").expect("the push is a message");
    let pinned = ("models".to_owned(), 1, Type::Message, true, false);
    assert_eq!(fields(push), [pinned], "the push's list moved");
    let listed = message(controller, "Welcome").expect("the welcome is a message");
    let listed = listed.field.iter().find(|field| field.name() == "hashing");
    assert_eq!(
        push.field[0].type_name(),
        listed.expect("the welcome lists the sizes").type_name(),
        "a push lists what a welcome lists"
    );
}

/// The word by which a gateway says that it reads its counts, by name and
/// number: a field of its `Hello`, a plain `bool`. A build before the word
/// writes none, which reads as a gateway that says no such word: its
/// session is sent no frame for a count alone.
#[test]
fn the_hellos_word_of_reading_counts_is_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let hello = message(controller, "Hello").expect("the hello is a message");
    let found: Vec<(String, i32, Type, bool, bool)> = fields(hello)
        .into_iter()
        .filter(|(name, _, _, _, _)| name == "reads_counts")
        .collect();
    let pinned = ("reads_counts".to_owned(), 18, Type::Bool, false, false);
    assert_eq!(found, [pinned], "the word's field moved");
}

#[test]
fn both_hellos_carry_one_settings_digest() {
    let set = compile_protocol().expect("the protocol compiles");
    let controller = file(&set, CONTROLLER_PROTO).expect("the controller contract");
    for (name, tag) in [("Hello", 19), ("ReplicaHello", 6)] {
        let found: Vec<_> = fields(message(controller, name).expect("a hello"))
            .into_iter()
            .filter(|(field, ..)| field == "settings_digest")
            .collect();
        let pinned = ("settings_digest".to_owned(), tag, Type::Bytes, false, false);
        assert_eq!(found, [pinned], "{name}");
    }
}

/// A request's hard demands on its frame, by name and number: the field of
/// the request, the message whole, and the places a request's media by
/// reference may be processed. The field and the places are named by their
/// own types. The field is a message: its absence says the
/// request demands nothing, so the frame of a host older than the field is
/// decided as it was.
#[test]
fn the_demands_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let request = message(controller, "DecideRequest").expect("the request is a message");
    let found: Vec<(String, i32, Type)> = fields(request)
        .into_iter()
        .filter(|(name, _, _, _, _)| name == "demands")
        .map(|(name, number, kind, _, _)| (name, number, kind))
        .collect();
    let pinned = ("demands".to_owned(), 9, Type::Message);
    assert_eq!(found, [pinned], "the demands' field moved");

    let demands = message(controller, "Demands").expect("Demands is in the controller file");
    let found: Vec<(String, i32, Type)> = fields(demands)
        .into_iter()
        .map(|(name, number, kind, _, _)| (name, number, kind))
        .collect();
    let parts = [
        ("runtime", 1, Type::Uint32),
        ("vision", 2, Type::Bool),
        ("references", 3, Type::Enum),
        ("input_window", 4, Type::Uint32),
        ("output_window", 5, Type::Uint32),
        ("decoding", 6, Type::Uint32),
        ("realtime", 7, Type::Bool),
        ("cache_salt", 8, Type::Bool),
        ("extra_key", 9, Type::Bool),
        ("prefill_vision", 10, Type::Bool),
        ("references_unless_stripped", 11, Type::Enum),
        ("media_hints", 12, Type::Bool),
        ("media_detail", 13, Type::Bool),
    ];
    let parts: Vec<(String, i32, Type)> = parts
        .iter()
        .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind))
        .collect();
    assert_eq!(found, parts, "a part of a demand moved");

    // Each of the two by its own type: a field of another message's or
    // another enum's type would read by other names.
    let typed = |message: &DescriptorProto, name: &str| -> Vec<String> {
        let named = message.field.iter().filter(|field| field.name() == name);
        named.map(|field| field.type_name().to_owned()).collect()
    };
    assert_eq!(typed(request, "demands"), [".smg.policy.v1.Demands"]);
    assert_eq!(
        typed(demands, "references"),
        [".smg.policy.v1.Demands.References"]
    );

    let places = enum_values(controller, "Demands.References").expect("the places are an enum");
    let pinned = [
        ("REFERENCES_NONE", 0),
        ("REFERENCES_ANY", 1),
        ("REFERENCES_CALLER", 2),
        ("REFERENCES_WORKER", 3),
    ];
    let pinned: Vec<(String, i32)> = pinned
        .iter()
        .map(|(name, number)| ((*name).to_owned(), *number))
        .collect();
    assert_eq!(places, pinned, "a place of media by reference moved");
}

/// What a registration states and its answer tells, by name and number: the
/// prober's settings (one message for the registration and the row), the
/// row's rank and engine, the two thresholds a row is judged by, what a
/// worker states for a request's hard demands (one message for the two),
/// whether it takes images, and its end of the encode handoff (one message
/// for the two).
const MEMBERSHIP_FIELDS: &[(&str, &[ResumeField])] = &[
    (
        "HealthPolicy",
        &[
            ("failure_threshold", 1, Type::Uint32),
            ("success_threshold", 2, Type::Uint32),
            ("check_interval_ms", 3, Type::Uint32),
            ("timeout_ms", 4, Type::Uint32),
            ("disabled", 5, Type::Bool),
        ],
    ),
    (
        "OverloadThresholds",
        &[
            ("queue_limit", 1, Type::Uint32),
            ("kv_usage_permille", 2, Type::Uint32),
        ],
    ),
    (
        "WorkerRow",
        &[
            ("dp_rank", 23, Type::Uint32),
            ("engine", 24, Type::String),
            ("health_policy", 25, Type::Message),
            ("maker", 27, Type::Message),
            ("demand_facts", 28, Type::Message),
            ("vision", 29, Type::Bool),
            ("encode", 30, Type::Message),
            ("priority", 31, Type::Sint32),
            ("drain_settle_secs", 32, Type::Uint32),
        ],
    ),
    (
        "EncodeOffer",
        &[
            ("handoff", 1, Type::Enum),
            ("producer", 2, Type::Bool),
            ("consumer", 3, Type::Bool),
            ("connector", 4, Type::String),
            ("references", 5, Type::Bool),
            ("contract", 6, Type::String),
        ],
    ),
    (
        "DemandFacts",
        &[
            ("runtime", 1, Type::Uint32),
            ("references", 2, Type::Bool),
            ("host_pipeline", 3, Type::Bool),
            ("window", 4, Type::Uint32),
            ("decoding", 5, Type::Uint32),
        ],
    ),
    (
        "Maker",
        &[("provider", 1, Type::String), ("key", 2, Type::String)],
    ),
    (
        "WorkerSpec",
        &[
            ("health_policy", 14, Type::Message),
            ("demand_facts", 15, Type::Message),
            ("vision", 16, Type::Bool),
            ("encode", 17, Type::Message),
            ("priority", 18, Type::Sint32),
            ("drain_settle_secs", 19, Type::Uint32),
        ],
    ),
];

/// A membership change on the plugin wire, by name and number: a plugin
/// built against protocol 1 reads the first four fields and the kinds to
/// `KIND_SNAPSHOT` as it did, and protocol 2 added the kind a worker left
/// with its field `models`.
#[test]
fn the_plugin_wires_membership_change_is_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    let compiled = message(plugin, "MembershipChange")
        .unwrap_or_else(|| panic!("MembershipChange is missing from {PLUGIN_PROTO}"));
    let found: Vec<(String, i32, Type, bool)> = fields(compiled)
        .into_iter()
        .map(|(name, number, kind, repeated, _)| (name, number, kind, repeated))
        .collect();
    let expected = [
        ("kind", 1, Type::Enum, false),
        ("worker_id", 2, Type::Fixed64, false),
        ("old_worker_id", 3, Type::Fixed64, false),
        ("ids", 4, Type::Fixed64, true),
        ("models", 5, Type::String, true),
    ]
    .map(|(name, number, kind, repeated)| (name.to_owned(), number, kind, repeated));
    assert_eq!(found, expected, "a field of the membership change moved");
    let kinds = enum_values(plugin, "MembershipChange.Kind").expect("the kinds are an enum");
    let pinned = [
        "KIND_UNSPECIFIED",
        "KIND_ADDED",
        "KIND_REMOVED",
        "KIND_REPLACED",
        "KIND_RELABELLED",
        "KIND_RESIZED",
        "KIND_SNAPSHOT",
        "KIND_LEFT",
    ];
    let pinned: Vec<(String, i32)> = (0..)
        .zip(pinned)
        .map(|(number, name)| (name.to_owned(), number))
        .collect();
    assert_eq!(kinds, pinned, "a kind of the membership change moved");
}

#[test]
fn the_membership_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    for (message_name, expected) in MEMBERSHIP_FIELDS {
        let compiled = message(controller, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {CONTROLLER_PROTO}"));
        // The four small messages are pinned whole, the two rows by the
        // fields named here.
        let whole = matches!(
            *message_name,
            "HealthPolicy" | "OverloadThresholds" | "DemandFacts" | "EncodeOffer"
        );
        let found: Vec<(String, i32, Type)> = fields(compiled)
            .into_iter()
            .filter(|(name, _, _, _, _)| {
                whole
                    || expected
                        .iter()
                        .any(|(pinned, _, _)| *pinned == name.as_str())
            })
            .map(|(name, number, kind, _, _)| (name, number, kind))
            .collect();
        let expected: Vec<(String, i32, Type)> = expected
            .iter()
            .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind))
            .collect();
        assert_eq!(found, expected, "{message_name}: a membership field moved");
    }

    // The offer's form by its own type: a field of another enum's type
    // would read the same numbers by other names. A form keeps its number.
    let offer = message(controller, "EncodeOffer").expect("EncodeOffer is in the controller file");
    let typed: Vec<&str> = offer
        .field
        .iter()
        .filter(|field| field.name() == "handoff")
        .map(|field| field.type_name())
        .collect();
    assert_eq!(typed, [".smg.policy.v1.EncodeHandoff"]);
    assert_eq!(
        enum_values(controller, "EncodeHandoff"),
        Some(proto_enum(
            "ENCODE_HANDOFF",
            &["Push", "Rendezvous", "PreparedInput"]
        ))
    );

    // The two thresholds no judge read left the message: their numbers and
    // names stay reserved, so a reader brings one back under a new number.
    let overload = message(controller, "OverloadThresholds")
        .expect("OverloadThresholds is in the controller file");
    let reserved: Vec<i32> = overload
        .reserved_range
        .iter()
        .flat_map(|range| range.start()..range.end())
        .collect();
    assert_eq!(reserved, [3, 4], "the reserved numbers");
    assert_eq!(
        overload.reserved_name,
        strings(&["in_flight_limit", "waiting_tokens_limit"])
    );

    // A status keeps its number; the failed one is the last.
    assert_eq!(
        enum_values(controller, "WorkerStatus"),
        Some(proto_enum(
            "WORKER_STATUS",
            &["Pending", "Ready", "NotReady", "Draining", "Failed"]
        ))
    );
}

/// The ingestion scope left the principal's scopes with its two relay calls:
/// its number and its name stay reserved, so a later scope takes neither.
#[test]
fn the_principals_scopes_keep_the_ingestion_scopes_number_and_name_reserved() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    assert_eq!(
        enum_values(controller, "Principal.Scope"),
        Some(vec![
            ("SCOPE_UNSPECIFIED".to_owned(), 0),
            ("SCOPE_GATEWAY".to_owned(), 1),
            ("SCOPE_CONTROL".to_owned(), 3),
            ("SCOPE_REPLICATION".to_owned(), 4),
        ])
    );
    let scopes = message(controller, "Principal")
        .and_then(|principal| principal.enum_type.iter().find(|e| e.name() == "Scope"))
        .expect("Principal.Scope is in the controller file");
    let reserved: Vec<i32> = scopes
        .reserved_range
        .iter()
        .flat_map(|range| range.start()..=range.end())
        .collect();
    assert_eq!(reserved, [2], "the reserved number");
    assert_eq!(scopes.reserved_name, strings(&["SCOPE_INGESTION"]));
}

/// A pair's class left the pairing descriptor, and a snapshot's pair rows
/// left with their message: no writer filled either. Whether a worker takes
/// images left the descriptor for a field of the registration and of the
/// row: no build took or told it there. So did a worker's end of the encode
/// handoff, five numbers, for a message of its own. The numbers and names
/// stay reserved, so a later field takes none of them, and no message takes
/// the name of the one that left.
#[test]
fn the_pair_class_and_the_pair_rows_keep_their_numbers_and_names_reserved() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let left: [(&str, &[i32], &[&str]); 2] = [
        (
            "PairingDescriptor",
            &[8, 11, 9, 10, 12, 13, 14],
            &[
                "pair_class",
                "vision",
                "ec_producer",
                "ec_consumer",
                "encode_handoff",
                "ec_connector",
                "encode_references",
            ],
        ),
        ("Snapshot", &[9], &["pairs"]),
    ];
    for (message_name, numbers, names) in left {
        let compiled = message(controller, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {CONTROLLER_PROTO}"));
        let reserved: Vec<i32> = compiled
            .reserved_range
            .iter()
            .flat_map(|range| range.start()..range.end())
            .collect();
        assert_eq!(reserved, numbers, "{message_name}: the reserved numbers");
        assert_eq!(
            compiled.reserved_name,
            strings(names),
            "{message_name}: the reserved names"
        );
    }
    assert!(
        message(controller, "PairRow").is_none(),
        "no message takes the name of the pair row that left"
    );
}

/// The pair rows' slice left the snapshot request behind its rows: its
/// number and its name stay reserved, so a later slice takes neither.
#[test]
fn the_snapshots_slices_keep_the_pair_slices_number_and_name_reserved() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    assert_eq!(
        enum_values(controller, "SnapshotRequest.Slice"),
        Some(vec![
            ("SLICE_UNSPECIFIED".to_owned(), 0),
            ("SLICE_WORKERS".to_owned(), 1),
            ("SLICE_HEALTH".to_owned(), 2),
            ("SLICE_LOADS".to_owned(), 3),
            ("SLICE_SESSIONS".to_owned(), 4),
            ("SLICE_LEASES".to_owned(), 5),
            ("SLICE_SPEC".to_owned(), 7),
            ("SLICE_PLUGINS".to_owned(), 8),
            ("SLICE_KV_INDEX".to_owned(), 9),
            ("SLICE_GATEWAYS".to_owned(), 10),
        ])
    );
    let slices = message(controller, "SnapshotRequest")
        .and_then(|request| request.enum_type.iter().find(|e| e.name() == "Slice"))
        .expect("SnapshotRequest.Slice is in the controller file");
    let reserved: Vec<i32> = slices
        .reserved_range
        .iter()
        .flat_map(|range| range.start()..=range.end())
        .collect();
    assert_eq!(reserved, [6], "the reserved number");
    assert_eq!(slices.reserved_name, strings(&["SLICE_PAIRS"]));
}

/// The lease-id layout's bounds as `LeaseOrigin` states them: terms below
/// 2^31 fit the 31 id bits, the per-term counter starts at 1 and never wraps
/// into the term bits, so a controller-minted id is never 0 and never repeats
/// across terms. The sentences are pinned beside the layout they bound.
#[test]
fn the_lease_id_layout_states_its_bounds() {
    let proto = std::fs::read_to_string(contracts_dir().join(PLUGIN_PROTO))
        .expect("the plugin protocol reads");
    for sentence in [
        "terms\n// stay below 2^31",
        "the counter starts at 1",
        "bumps its term before it mints again",
        "never 0 and\n// never repeats across terms",
    ] {
        assert!(
            proto.contains(sentence),
            "LeaseOrigin states the id bounds: {sentence:?}"
        );
    }
}

/// The hello version fields: `PluginHello` offers a range on a Decide stream
/// and one version (`protocol_min` = `protocol_max`) on an Observe stream;
/// `PluginHelloAck.protocol` is the version a Decide stream settled, the one
/// every Observe hello of that instance then names.
type HelloField = (&'static str, i32, Type);

const HELLO_FIELDS: &[(&str, &[HelloField])] = &[
    (
        "PluginHello",
        &[
            ("protocol_min", 1, Type::Uint32),
            ("protocol_max", 2, Type::Uint32),
        ],
    ),
    ("PluginHelloAck", &[("protocol", 1, Type::Uint32)]),
];

#[test]
fn the_hello_version_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    for (message_name, expected) in HELLO_FIELDS {
        let compiled = message(plugin, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {PLUGIN_PROTO}"));
        let found: Vec<(String, i32, Type)> = fields(compiled)
            .into_iter()
            .filter(|(name, _, _, _, _)| {
                expected
                    .iter()
                    .any(|(pinned, _, _)| *pinned == name.as_str())
            })
            .map(|(name, number, kind, _, _)| (name, number, kind))
            .collect();
        let expected: Vec<(String, i32, Type)> = expected
            .iter()
            .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind))
            .collect();
        assert_eq!(
            found, expected,
            "{message_name}: a hello version field moved"
        );
    }
}

/// The decline a plugin answers a stage with: `stage` is Stage bits, `reason`
/// the enum, `detail` free text; a frame declining a stage and filling that
/// stage's answer field is invalid.
type DeclineField = (&'static str, i32, Type);

const DECLINE_FIELDS: &[(&str, &[DeclineField])] = &[(
    "Decline",
    &[
        ("stage", 1, Type::Uint32),
        ("reason", 2, Type::Enum),
        ("detail", 3, Type::String),
    ],
)];

#[test]
fn the_decline_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    for (message_name, expected) in DECLINE_FIELDS {
        let compiled = message(plugin, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {PLUGIN_PROTO}"));
        let found: Vec<(String, i32, Type)> = fields(compiled)
            .into_iter()
            .map(|(name, number, kind, _, _)| (name, number, kind))
            .collect();
        let expected: Vec<(String, i32, Type)> = expected
            .iter()
            .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind))
            .collect();
        assert_eq!(found, expected, "{message_name}: a decline field moved");
    }
}

/// Every lease end names exactly one lifecycle event: a completion, or a
/// release with its reason. An end with no event is the leak a stateful plugin
/// cannot see, so a `LeaseEnd` cause without a row here fails the test.
const LEASE_END_EVENTS: &[(&str, &str)] = &[
    ("CAUSE_COMPLETED", "completed"),
    ("CAUSE_RELEASED", "released(reason)"),
    ("CAUSE_EXPIRED", "released(REASON_EXPIRED)"),
    ("CAUSE_WORKER_REMOVED", "released(REASON_WORKER_REMOVED)"),
];

#[test]
fn every_lease_end_cause_names_one_lifecycle_event() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    let causes: Vec<String> = enum_values(controller, "LeaseEnd.Cause")
        .expect("LeaseEnd.Cause is an enum")
        .into_iter()
        .filter(|(_, number)| *number != 0)
        .map(|(name, _)| name)
        .collect();
    let mapped: Vec<String> = LEASE_END_EVENTS
        .iter()
        .map(|(cause, _)| (*cause).to_owned())
        .collect();
    assert_eq!(causes, mapped, "a LeaseEnd cause has no lifecycle event");
    let reasons: Vec<String> = enum_values(plugin, "Released.Reason")
        .expect("Released.Reason is an enum")
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    for (cause, event) in LEASE_END_EVENTS {
        if let Some(reason) = event
            .strip_prefix("released(")
            .and_then(|rest| rest.strip_suffix(')'))
            .filter(|reason| reason.starts_with("REASON_"))
        {
            assert!(
                reasons.iter().any(|r| r == reason),
                "{cause}: {reason} is not a Released.Reason"
            );
        }
    }
}

/// The decide frame's budget beside the request's: `PluginDecide.budget_micros`
/// is the plugin's own deadline, clamped to at most `request.budget_micros`.
type DecideField = (&'static str, i32, Type);

const DECIDE_FIELDS: &[(&str, &[DecideField])] = &[
    (
        "PluginDecide",
        &[
            ("stages", 5, Type::Uint32),
            ("budget_micros", 7, Type::Uint32),
        ],
    ),
    ("RequestFacts", &[("budget_micros", 14, Type::Uint32)]),
];

#[test]
fn the_decide_budget_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    for (message_name, expected) in DECIDE_FIELDS {
        let compiled = message(plugin, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {PLUGIN_PROTO}"));
        let found: Vec<(String, i32, Type)> = fields(compiled)
            .into_iter()
            .filter(|(name, _, _, _, _)| {
                expected
                    .iter()
                    .any(|(pinned, _, _)| *pinned == name.as_str())
            })
            .map(|(name, number, kind, _, _)| (name, number, kind))
            .collect();
        let expected: Vec<(String, i32, Type)> = expected
            .iter()
            .map(|(name, number, kind)| ((*name).to_owned(), *number, *kind))
            .collect();
        assert_eq!(found, expected, "{message_name}: a budget field moved");
    }
}

/// The replication rejoin: `ReplicaHello` names its last applied position and
/// the term it was written under, every batch names the write term of its
/// events, a snapshot names the write term of the position it is consistent
/// with. The pin holds names, numbers and types; the mismatch answer is the
/// conformance suite's to check.
type ReplicaField = (&'static str, i32, Type);

const REPLICA_FIELDS: &[(&str, &[ReplicaField])] = &[
    (
        "ReplicaHello",
        &[
            ("replica_id", 1, Type::String),
            ("last_applied_seq", 2, Type::Uint64),
            ("term_seen", 3, Type::Uint64),
            ("max_backlog", 4, Type::Uint32),
            ("last_applied_term", 5, Type::Uint64),
            ("settings_digest", 6, Type::Bytes),
            ("rate_limit_copies", 7, Type::Bool),
        ],
    ),
    (
        "ReplicationBatch",
        &[
            ("first_seq", 1, Type::Uint64),
            ("term", 2, Type::Uint64),
            ("events", 3, Type::Message),
            ("resync_required", 4, Type::Bool),
            ("snapshot", 5, Type::Message),
            ("head_seq", 6, Type::Uint64),
            ("acquired_at_micros", 7, Type::Uint64),
            ("acquired_by", 8, Type::String),
            ("acquired_term", 9, Type::Uint64),
        ],
    ),
    (
        "Snapshot",
        &[
            ("term", 1, Type::Uint64),
            ("replication_seq", 15, Type::Uint64),
            ("replication_term", 18, Type::Uint64),
        ],
    ),
];

#[test]
fn the_replica_rejoin_fields_are_pinned() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    for (message_name, expected) in REPLICA_FIELDS {
        let compiled = message(controller, message_name)
            .unwrap_or_else(|| panic!("{message_name} is missing from {CONTROLLER_PROTO}"));
        let found: Vec<_> = fields(compiled)
            .into_iter()
            .filter(|(name, _, _, _, _)| {
                expected
                    .iter()
                    .any(|(pinned, _, _)| *pinned == name.as_str())
            })
            .collect();
        let expected: Vec<_> = expected
            .iter()
            .map(|&(name, number, kind)| (name.to_owned(), number, kind, name == "events", false))
            .collect();
        assert_eq!(found, expected, "{message_name}: a rejoin field moved");
    }
    for (owner, number) in [("ReplicationEvent", 10), ("ReplicationSnapshot", 7)] {
        let field = message(controller, owner)
            .and_then(|m| m.field.iter().find(|field| field.name() == "rate_limits"))
            .unwrap_or_else(|| panic!("{owner}.rate_limits is missing"));
        assert_eq!(field.number(), number, "{owner}.rate_limits");
        assert_eq!(field.r#type(), Type::Message);
        assert_eq!(field.type_name(), ".smg.policy.v1.RateLimitCopy");
        assert_eq!(field.label(), Label::Optional);
    }
}

#[test]
fn a_rate_limit_copy_pins_each_amount_and_its_number() {
    let set = compile_protocol().expect("protoc compiles the two protocol files");
    let controller =
        file(&set, CONTROLLER_PROTO).expect("the controller file is in the descriptor set");
    assert_eq!(
        enum_values(controller, "RateLimitCopy.By"),
        Some(proto_enum("BY", &["Tenant", "Admission"]))
    );
    let copy = message(controller, "RateLimitCopy").expect("RateLimitCopy is a message");
    let expected = [
        ("generation", 1, Type::Uint64),
        ("digest", 2, Type::String),
        ("admission", 3, Type::String),
        ("limit_index", 4, Type::Uint32),
        ("by", 5, Type::Enum),
        ("source_seq", 6, Type::Uint64),
        ("age_micros", 7, Type::Uint64),
        ("amount_mask", 8, Type::Uint32),
        ("refund_mask", 9, Type::Uint32),
        ("page", 10, Type::Uint32),
        ("last_page", 11, Type::Bool),
        ("replacement_seq", 12, Type::Uint64),
        ("tenant_fingerprints", 13, Type::Fixed64),
        ("spent", 14, Type::Double),
    ]
    .map(|(name, number, kind)| {
        let repeated = matches!(name, "tenant_fingerprints" | "spent");
        (name.to_owned(), number, kind, repeated, false)
    });
    assert_eq!(fields(copy), expected, "the rate limit copy layout moved");
    for field in &copy.field {
        if field.label() == Label::Repeated {
            let packed = field.options.as_ref().and_then(|options| options.packed);
            assert_eq!(packed, Some(true), "{} must be packed", field.name());
        }
        if field.name() == "by" {
            assert_eq!(field.type_name(), ".smg.policy.v1.RateLimitCopy.By");
        }
    }
    let plugin = file(&set, PLUGIN_PROTO).expect("the plugin file is in the descriptor set");
    let amounts = [
        "Requests",
        "Tokens",
        "OutputTokens",
        "UncachedTokens",
        "CachedTokens",
        "InputTokens",
    ];
    assert_eq!(
        enum_values(plugin, "LimitAmount"),
        Some(proto_enum("LIMIT_AMOUNT", &amounts))
    );
}

/// The session's value is stated once, beside `Identity` in the plugin
/// protocol, with a worked example: its numbers are what this crate makes,
/// so the published formula and the one function cannot part unseen.
#[test]
fn the_published_session_example_is_what_the_crate_makes() {
    let text = std::fs::read_to_string(contracts_dir().join(PLUGIN_PROTO))
        .expect("the plugin protocol is readable");
    let mut stated = vec![("the key's fingerprint", fingerprint(b"conversation-7"))];
    for (name, phase) in [
        ("single", Phase::Single),
        ("prefill", Phase::Prefill),
        ("decode", Phase::Decode),
        ("encode", Phase::Encode),
    ] {
        let session = {
            let mut facts = RequestFacts::default();
            facts.model = "model-a";
            facts.session_key = Identity::plain("conversation-7");
            facts.phase = phase;
            facts
        }
        .session();
        stated.push((name, session.get()));
    }
    for (what, value) in stated {
        let literal = format!("{value:#018x}");
        assert!(
            text.contains(&literal),
            "{PLUGIN_PROTO} does not state {literal} ({what})"
        );
    }
    // The formula's own constants and the example's inputs are in the text.
    for part in [
        "0x9e3779b97f4a7c15",
        "0xbf58476d1ce4e5b9",
        "0x94d049bb133111eb",
        "\"conversation-7\"",
        "\"model-a\"",
    ] {
        assert!(text.contains(part), "{PLUGIN_PROTO} does not state {part}");
    }
}
