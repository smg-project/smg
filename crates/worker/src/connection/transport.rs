//! Static per-transport capabilities held in `PROFILES` and exhaustive `ByTransport` lookup.
//!
//! Each `ConnectionMode` fills one row of `PROFILES` via `transport_profiles!`, so a new
//! transport does not build until its row decides each capability held here.

use crate::worker::ConnectionMode;

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TransportProfile {
    #[cfg(any(test, feature = "workflow"))]
    slot: TransportSlot,
    supports_kv_events: bool,
    supports_pushed_loads: bool,
    shares_kv_slot_across_ranks: bool,
}

macro_rules! transport_profiles {
    ($(
        ConnectionMode::$variant:ident => {
            kv_events: $kv_events:expr,
            pushed_loads: $pushed_loads:expr,
            shared_kv_slot: $shares_slot:expr $(,)?
        }
    ),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(usize)]
        enum TransportSlot { $($variant,)+ }
        const PROFILE_COUNT: usize = 0 $(+ { let _ = TransportSlot::$variant; 1 })+;
        const PROFILES: [TransportProfile; PROFILE_COUNT] = [
            $(TransportProfile {
                #[cfg(any(test, feature = "workflow"))]
                slot: TransportSlot::$variant,
                supports_kv_events: $kv_events,
                supports_pushed_loads: $pushed_loads,
                shares_kv_slot_across_ranks: $shares_slot,
            }),+
        ];
        impl TransportProfile {
            pub(crate) const fn of(mode: ConnectionMode) -> &'static Self {
                let slot = match mode {
                    $(ConnectionMode::$variant => TransportSlot::$variant as usize,)+
                };
                &PROFILES[slot]
            }
        }
    };
}

transport_profiles! {
    ConnectionMode::Http => { kv_events: false, pushed_loads: false, shared_kv_slot: false },
    ConnectionMode::Grpc => { kv_events: true, pushed_loads: true, shared_kv_slot: true },
    ConnectionMode::Zmq => { kv_events: false, pushed_loads: true, shared_kv_slot: false },
}

impl TransportProfile {
    pub(crate) const fn supports_kv_events(&self) -> bool {
        self.supports_kv_events
    }
    pub(crate) const fn supports_pushed_loads(&self) -> bool {
        self.supports_pushed_loads
    }
    pub(crate) const fn shares_kv_slot_across_ranks(&self) -> bool {
        self.shares_kv_slot_across_ranks
    }
}

/// Compile-time-exhaustive lookup table holding one entry per `ConnectionMode`.
#[cfg(any(test, feature = "workflow"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ByTransport<T> {
    http: T,
    grpc: T,
    zmq: T,
}

#[cfg(any(test, feature = "workflow"))]
impl<T> ByTransport<T> {
    pub(crate) const fn new(http: T, grpc: T, zmq: T) -> Self {
        Self { http, grpc, zmq }
    }
    pub(crate) const fn pick(&self, mode: ConnectionMode) -> &T {
        match TransportProfile::of(mode).slot {
            TransportSlot::Http => &self.http,
            TransportSlot::Grpc => &self.grpc,
            TransportSlot::Zmq => &self.zmq,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_transport_profile_reports_expected_kv_capabilities() {
        assert_eq!(PROFILES.len(), 3);

        let http = TransportProfile::of(ConnectionMode::Http);
        assert!(!http.supports_kv_events());
        assert!(!http.supports_pushed_loads());
        assert!(!http.shares_kv_slot_across_ranks());

        let grpc = TransportProfile::of(ConnectionMode::Grpc);
        assert!(grpc.supports_kv_events());
        assert!(grpc.supports_pushed_loads());
        assert!(grpc.shares_kv_slot_across_ranks());

        let zmq = TransportProfile::of(ConnectionMode::Zmq);
        assert!(!zmq.supports_kv_events());
        assert!(zmq.supports_pushed_loads());
        assert!(!zmq.shares_kv_slot_across_ranks());
    }

    #[test]
    fn by_transport_picks_the_entry_for_each_connection_mode() {
        let table = ByTransport::new("http-entry", "grpc-entry", "zmq-entry");
        assert_eq!(*table.pick(ConnectionMode::Http), "http-entry");
        assert_eq!(*table.pick(ConnectionMode::Grpc), "grpc-entry");
        assert_eq!(*table.pick(ConnectionMode::Zmq), "zmq-entry");
    }
}
