//! Ties each WIT record to the engine's Rust struct by an exhaustive destructuring and checks each
//! field's WIT spelling against the descriptor in [`super::types`].

use std::sync::atomic::AtomicU64;

use rustc_hash::FxHashMap;

use crate::{
    engine::{
        decision::{DecodePlacing, Pair, Target},
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{
            AffinityFacts, AffinityRows, Candidate, DecodeKv, Engines, HashKind, Header, Health,
            Identity, LoadRow, MediaCounts, ModelFingerprint, OverlapKind, OverloadRegime, Phase,
            PoolFacts, RequestFacts, Role, Session, SignalSource, WireModes, WorkerId,
            ZoneCapacity,
        },
    },
    policies::consistent_hashing::LentRing,
    tracking::lease::{Lease, LeaseId, LeaseKind, Outcome, Side, TransportClass},
};

pub(crate) trait Wit {
    const TY: &'static str;
}

macro_rules! wit {
    ($($t:ty => $s:literal),+ $(,)?) => {
        $(impl Wit for $t {
            const TY: &'static str = $s;
        })+
    };
}

wit! {
    u8 => "u8",
    u16 => "u16",
    u32 => "u32",
    u64 => "u64",
    i32 => "s32",
    bool => "bool",
    &str => "string",
    WorkerId => "u64",
    LeaseId => "u64",
    Role => "role",
    Phase => "phase",
    Side => "side",
    HashKind => "hash-kind",
    SignalSource => "signal-source",
    OverloadRegime => "overload-regime",
    LeaseKind => "lease-kind",
    TransportClass => "transport-class",
    Health => "health",
    WireModes => "wire-modes",
    Identity<'_> => "identity",
    LoadRow => "load",
    MediaCounts => "media",
    ZoneCapacity => "zone-capacity",
    Pair => "pair",
    &[u64] => "list<u64>",
    &[WorkerId] => "list<u64>",
    &[Header<'_>] => "list<tuple<u8, string>>",
    &[ZoneCapacity] => "list<zone-capacity>",
    Option<LoadRow> => "option<load>",
    Option<Pair> => "option<pair>",
    Session => "u64",
    SessionVerdict => "host-only",
    DecodeVerdict => "host-only",
    DecodePlacing => "host-only",
    OverlapKind => "host-only",
    ModelFingerprint => "host-only",
    Option<std::num::NonZeroU32> => "host-only",
    Option<&DecodeKv<'_>> => "host-only",
    &[AffinityFacts] => "host-only",
    Option<AffinityRows<'_>> => "host-only",
    Option<&crate::load::SignalCells> => "host-only",
    Option<&AtomicU64> => "host-only",
    Option<&FxHashMap<WorkerId, u32>> => "host-only",
    Engines<'_> => "host-only",
    Option<&dyn LentRing> => "host-only",
    Option<&[u64]> => "host-only",
}

// The table is typed by hand: an inner width that moves stops the build here.
const _: fn(WorkerId) -> u64 = |id| id.0;
const _: fn(LeaseId) -> u64 = |id| id.0;
const _: fn(Session) -> u64 = Session::get;
const _: fn(Header<'_>) -> (u8, &str) = |Header { name, value }| (name, value);

fn ty<T: Wit>(_: &T) -> &'static str {
    T::TY
}

pub(crate) struct Probe {
    pub(crate) record: &'static str,
    pub(crate) before: &'static [(&'static str, &'static str)],
    pub(crate) fields: Vec<(&'static str, &'static str)>,
}

fn kebab(field: &'static str) -> String {
    field.replace('_', "-")
}

macro_rules! probe {
    (@spelled $field:ident) => { stringify!($field) };
    (@spelled $field:ident $spelled:literal) => { $spelled };
    ($record:literal, before [$($bn:literal: $bt:literal),*], $ty:ident { $($field:ident $(as $spelled:literal)?),+ $(,)? } host [$($host:ident),*], $value:expr) => {{
        // The pattern names every field without `..`: that is the exhaustiveness proof, and the
        // bindings give each field's type for its WIT spelling.
        let $ty { $($field),+ } = $value;
        $(let _ = $host;)*
        let host: &[&str] = &[$(stringify!($host)),*];
        let fields: Vec<(&'static str, &'static str, &'static str)> =
            vec![$((stringify!($field), probe!(@spelled $field $($spelled)?), ty($field))),+];
        let fields = fields
            .into_iter()
            .filter(|(name, _, _)| !host.contains(name))
            .map(|(_, spelled, ty)| (spelled, ty))
            .collect();
        Probe { record: $record, before: &[$(($bn, $bt)),*], fields }
    }};
    // A field that `order` and `host` both leave out is not dropped: it follows the order, where
    // the descriptor's test names it.
    ($record:literal, before [$($bn:literal: $bt:literal),*],
     $ty:ident { $($field:ident),+ $(,)? } = $value:expr,
     $ty2:ident { $($field2:ident),+ $(,)? } = $value2:expr,
     order [$($ordered:ident),+ $(,)?] host [$($host:ident),*]) => {{
        let $ty { $($field),+ } = $value;
        let $ty2 { $($field2),+ } = $value2;
        $(let _ = $host;)*
        let named: &[&str] = &[$(stringify!($ordered),)+ $(stringify!($host)),*];
        let bound: Vec<(&'static str, &'static str)> = vec![
            $((stringify!($field), ty($field)),)+
            $((stringify!($field2), ty($field2))),+
        ];
        let mut fields: Vec<(&'static str, &'static str)> =
            vec![$((stringify!($ordered), ty($ordered))),+];
        fields.extend(bound.into_iter().filter(|(name, _)| !named.contains(name)));
        Probe { record: $record, before: &[$(($bn, $bt)),*], fields }
    }};
}

pub(crate) fn all() -> Vec<Probe> {
    let candidate = Candidate::default();
    let affinity = AffinityFacts::default();
    let load = LoadRow::default();
    let media = MediaCounts::default();
    let request = RequestFacts::default();
    let zone = ZoneCapacity::default();
    let pool = PoolFacts::default();
    let lease = Lease::default();
    let pair = Pair::default();
    let target = Target::default();
    let outcome = Outcome::reported(0, TransportClass::Ok);
    vec![
        probe!("load", before [], LoadRow {
            running, queued, waiting_uncached_tokens, kv_usage_permille, active_kv_permille,
            live_rate, resident_tokens, resident_counted, report_age_ms, source, max_running,
            queue_complete, placeholder_waiting_uncached_tokens, overlap_window_micros,
            overlap_kind,
        } host [resident_counted, queue_complete, placeholder_waiting_uncached_tokens, overlap_window_micros, overlap_kind], &load),
        probe!("candidate", before [],
            Candidate {
                position, id, role, dp_rank, dp_size, health, wire_modes, engine_kind, connector,
                in_flight, load, load_sampled_at_micros, session_hit, session_in_flight,
                pair_class, has_capacity, has_room, zone, labels, ec_compatible, vision,
                host_local, active_sessions, key, engine, decode_slot, load_publication,
            } = &candidate,
            AffinityFacts {
                overlap_blocks, predicted_blocks, admitted_age_ms, indexed_growth, indexed_blocks,
            } = &affinity,
            order [
                id, role, dp_rank, dp_size, health, wire_modes, engine_kind, connector, in_flight,
                load, overlap_blocks, predicted_blocks, session_hit, session_in_flight,
                pair_class, has_capacity, has_room, admitted_age_ms, indexed_growth, zone,
                labels, ec_compatible, vision, host_local, active_sessions, key, indexed_blocks,
            ] host [position, load_sampled_at_micros, engine, decode_slot, load_publication]),
        probe!("media", before [], MediaCounts { images, audio, video, bytes } host [], &media),
        probe!("request", before [], RequestFacts {
            model, namespace_seed, tenant, priority, streaming, max_output_tokens,
            prompt_tokens, block_hashes, hash_kind, session_key, phase, attempt, tried,
            budget_micros, headers, media, seed, block_size, prompt_chars, prompt_bytes, now_micros,
            session_counted, affinity, named,
            model_fingerprint, signal_cells, client_key, ring, ring_positions,
            decode_ring_positions, session_key_from_rid, held_tokens, decode_kv,
            no_placeholder_waiting,
        } host [
            prompt_chars, prompt_bytes, now_micros,
            session_counted,
            affinity, named, model_fingerprint, signal_cells, client_key, ring, ring_positions,
            decode_ring_positions, session_key_from_rid, held_tokens, decode_kv,
            no_placeholder_waiting
        ],
        &request),
        probe!("zone-capacity", before [], ZoneCapacity { zone, healthy, total } host [], &zone),
        probe!("pool", before [], PoolFacts {
            pool_size, membership_epoch, ring_epoch, regime, generation, zones, reach,
            reported, engines, word, places,
        } host [reach, reported, engines, word, places], &pool),
        // The lease's session crosses as `session-key`, the name both contracts still spell and a
        // gateway's client reads.
        probe!("lease", before [], Lease {
            id, kind, side, target_index, booked, generation, session as "session-key",
            session_verdict, issued_micros, tokens, chars, bytes,
        } host [booked, session_verdict, issued_micros, chars, bytes], &lease),
        probe!("pair", before [], Pair {
            decode_position, decode_id, decode_dp_rank, decode_verdict, decode_placing,
        } host [decode_position, decode_verdict, decode_placing], &pair),
        probe!("target", before [], Target { position, id, dp_rank, pair } host [position], &target),
        probe!("completed", before ["lease": "lease"], Outcome {
            side, served, status, class, ttft_micros, tokens_in, tokens_out, duration_micros,
            tokens_cached,
        } host [tokens_cached], &outcome),
    ]
}

/// One line for each probe whose struct and WIT descriptor differ in fields, order or types (the
/// WIT-only fields in front); empty when none differs.
pub fn drift() -> Vec<String> {
    let mut drift = Vec::new();
    for probe in all() {
        let Some(item) = super::record(probe.record) else {
            drift.push(format!("{}: no record in the descriptors", probe.record));
            continue;
        };
        let expected: Vec<(String, &str)> = probe
            .before
            .iter()
            .map(|(n, t)| ((*n).to_string(), *t))
            .chain(probe.fields.iter().map(|(n, t)| (kebab(n), *t)))
            .collect();
        let actual: Vec<(String, &str)> = item
            .fields()
            .iter()
            .map(|f| (f.name.to_string(), f.ty))
            .collect();
        if expected != actual {
            drift.push(format!(
                "{}: the struct reads {expected:?}, the descriptor {actual:?}",
                probe.record
            ));
        }
    }
    drift
}

#[cfg(test)]
#[path = "../../../tests/unit/plugins/wit/probes/tests.rs"]
mod tests;
