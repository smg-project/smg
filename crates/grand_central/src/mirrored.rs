//! Each list is held by the compiler: a pattern naming every field without `..`, or a `match`
//! naming every case with no wildcard arm, so a changed type stops the build.

use crate::{
    engine::{
        AffinityFacts, Candidate, Constraints, HashKind, Health, LiftedVeto, LimitAmount, LoadRow,
        MediaCounts, OverloadRegime, Pair, PoolFacts, Queue, RequestFacts, Shed, SignalSource,
        Target, Trace, ZoneCapacity,
    },
    tracking::{Lease, LeaseKind, Membership, Outcome, ReleaseReason, Signal, TransportClass},
};

/// A field written `name as "spelled"` is listed under the name the contracts spell, while the
/// pattern still names the struct's own field.
#[doc(hidden)]
#[macro_export]
macro_rules! record {
    (@spelled $field:ident) => { stringify!($field) };
    (@spelled $field:ident $spelled:literal) => { $spelled };
    ($ty:ty, $name:ident { $($field:ident $(as $spelled:literal)?),+ $(,)? }) => {{
        // Never called: its pattern is the exhaustiveness proof.
        fn exhaustive(value: $ty) {
            let $name { $($field: _),+ } = value;
        }
        let _: fn($ty) = exhaustive;
        &[$($crate::record!(@spelled $field $($spelled)?)),+][..]
    }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! cases {
    ($ty:ty, $name:ident { $($case:ident),+ $(,)? }) => {{
        fn exhaustive(value: $ty) {
            match value { $($name::$case { .. } => {}),+ }
        }
        let _: fn($ty) = exhaustive;
        &[$(stringify!($case)),+][..]
    }};
}

#[must_use]
pub fn outcome() -> &'static [&'static str] {
    record!(
        Outcome,
        Outcome {
            side,
            served,
            status,
            class,
            ttft_micros,
            tokens_in,
            tokens_out,
            duration_micros,
            tokens_cached,
        }
    )
}

#[must_use]
pub fn transport_class() -> &'static [&'static str] {
    cases!(
        TransportClass,
        TransportClass {
            Ok,
            ClientError,
            ServerError,
            ConnectFailed,
            Timeout,
            Cancelled,
        }
    )
}

#[must_use]
pub fn release_reason() -> &'static [&'static str] {
    cases!(
        ReleaseReason,
        ReleaseReason {
            Abandoned,
            LateDecision,
            ClientGone,
            CommitFailed,
            Expired,
            WorkerRemoved,
            Preempted,
        }
    )
}

#[must_use]
pub fn membership() -> &'static [&'static str] {
    cases!(
        Membership<'_>,
        Membership {
            Added,
            Removed,
            Replaced,
            Relabelled,
            Resized,
            Snapshot,
            Left,
        }
    )
}

#[must_use]
pub fn signal() -> &'static [&'static str] {
    cases!(
        Signal<'_>,
        Signal {
            Load,
            Health,
            GatewayVeto,
        }
    )
}

#[must_use]
pub fn candidate() -> &'static [&'static str] {
    record!(
        Candidate,
        Candidate {
            position,
            id,
            role,
            dp_rank,
            dp_size,
            health,
            wire_modes,
            engine_kind,
            connector,
            in_flight,
            load,
            load_sampled_at_micros,
            decode_slot,
            load_publication,
            running_window,
            session_hit,
            session_in_flight,
            pair_class,
            has_capacity,
            has_room,
            zone,
            labels,
            ec_compatible,
            vision,
            host_local,
            active_sessions,
            key,
            engine,
        }
    )
}

#[must_use]
pub fn affinity_facts() -> &'static [&'static str] {
    record!(
        AffinityFacts,
        AffinityFacts {
            overlap_blocks,
            predicted_blocks,
            admitted_age_ms,
            indexed_growth,
            indexed_blocks,
            cut,
        }
    )
}

#[must_use]
pub fn request_facts() -> &'static [&'static str] {
    record!(
        RequestFacts<'_>,
        RequestFacts {
            model,
            namespace_seed,
            tenant,
            priority,
            streaming,
            max_output_tokens,
            prompt_tokens,
            block_hashes,
            hash_kind,
            session_key,
            phase,
            attempt,
            tried,
            budget_micros,
            headers,
            media,
            seed,
            block_size,
            prompt_chars,
            prompt_bytes,
            now_micros,
            session_counted,
            affinity,
            named,
            model_fingerprint,
            signal_cells,
            client_key,
            session_key_from_rid,
            ring,
            ring_positions,
            decode_ring_positions,
            held_tokens,
            decode_kv,
            estimates,
        }
    )
}

#[must_use]
pub fn load_row() -> &'static [&'static str] {
    record!(
        LoadRow,
        LoadRow {
            running,
            queued,
            waiting_uncached_tokens,
            kv_usage_permille,
            active_kv_permille,
            live_rate,
            resident_tokens,
            resident_counted,
            report_age_ms,
            source,
            max_running,
            queue_complete,
            lone_estimate_lead_ms,
        }
    )
}

#[must_use]
pub fn constraints() -> &'static [&'static str] {
    record!(
        Constraints<'_>,
        Constraints {
            excluded,
            wire_modes,
            overload_lifted,
            decode_later,
            counted_on_decode,
            subset_hint,
            demands,
            stalled,
            held,
            places,
            target_worker,
            counted,
            hard_excluded
        }
    )
}

#[must_use]
pub fn pool_facts() -> &'static [&'static str] {
    record!(
        PoolFacts<'_>,
        PoolFacts {
            pool_size,
            membership_epoch,
            ring_epoch,
            regime,
            generation,
            zones,
            reach,
            reported,
            engines,
            word,
            places,
            whole_key,
            places_key,
            engines_key,
        }
    )
}

#[must_use]
pub fn zone_capacity() -> &'static [&'static str] {
    record!(
        ZoneCapacity,
        ZoneCapacity {
            zone,
            healthy,
            total
        }
    )
}

#[must_use]
pub fn media_counts() -> &'static [&'static str] {
    record!(
        MediaCounts,
        MediaCounts {
            images,
            audio,
            video,
            bytes
        }
    )
}

#[must_use]
pub fn health() -> &'static [&'static str] {
    record!(
        Health,
        Health {
            healthy,
            breaker_open,
            stalled,
            draining,
            overloaded
        }
    )
}

#[must_use]
pub fn hash_kind() -> &'static [&'static str] {
    cases!(HashKind, HashKind { Token, Text })
}

#[must_use]
pub fn signal_source() -> &'static [&'static str] {
    cases!(
        SignalSource,
        SignalSource {
            None,
            Events,
            Scrape,
            Relay,
            Poll
        }
    )
}

#[must_use]
pub fn overload_regime() -> &'static [&'static str] {
    cases!(
        OverloadRegime,
        OverloadRegime {
            None,
            Partial,
            Saturated
        }
    )
}

#[must_use]
pub fn target() -> &'static [&'static str] {
    record!(
        Target,
        Target {
            position,
            id,
            dp_rank,
            pair
        }
    )
}

#[must_use]
pub fn pair() -> &'static [&'static str] {
    record!(
        Pair,
        Pair {
            decode_position,
            decode_id,
            decode_dp_rank,
            decode_verdict,
            decode_placing
        }
    )
}

#[must_use]
pub fn shed() -> &'static [&'static str] {
    record!(
        Shed,
        Shed {
            reason,
            emptied_by,
            retry_after_secs,
            wait_allowed,
            amount,
            side,
            trace
        }
    )
}

#[must_use]
pub fn limit_amount() -> &'static [&'static str] {
    cases!(
        LimitAmount,
        LimitAmount {
            Requests,
            Tokens,
            OutputTokens,
            UncachedTokens,
            CachedTokens,
            InputTokens
        }
    )
}

#[must_use]
pub fn queue() -> &'static [&'static str] {
    record!(
        Queue,
        Queue {
            ticket,
            max_wait_micros,
            trace
        }
    )
}

#[must_use]
pub fn trace() -> &'static [&'static str] {
    record!(
        Trace,
        Trace {
            profile,
            survivors,
            top,
            top_len,
            seed,
            generation,
            lifted
        }
    )
}

#[must_use]
pub fn lease() -> &'static [&'static str] {
    record!(
        Lease,
        Lease {
            id,
            kind,
            side,
            target_index,
            booked,
            generation,
            session as "session_key",
            session_verdict,
            issued_micros,
            tokens,
            chars,
            bytes,
        }
    )
}

#[must_use]
pub fn lease_kind() -> &'static [&'static str] {
    cases!(
        LeaseKind,
        LeaseKind {
            Credit,
            Reservation
        }
    )
}

#[must_use]
pub fn lifted_veto() -> &'static [&'static str] {
    cases!(
        LiftedVeto,
        LiftedVeto {
            None,
            Overload,
            Liveness
        }
    )
}
