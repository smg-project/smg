//! On a prefill side the engine dispatches by `bootstrap_room % dp_size` and its KV sender fails a
//! request run elsewhere, so a conflicting `data_parallel_rank` yields to the room.

use std::sync::atomic::{AtomicBool, Ordering};

use tracing::{debug, warn, Level};

#[derive(Debug, Default)]
pub(crate) struct PinYieldNote {
    warned: AtomicBool,
}

impl PinYieldNote {
    pub(crate) fn log(&self, request_id: &str, pin: i32, room: i64, ranks: u32) -> Level {
        // A load first: after the first yield this is the per-request path.
        let first =
            !self.warned.load(Ordering::Relaxed) && !self.warned.swap(true, Ordering::Relaxed);
        if first {
            warn!(
                request_id,
                data_parallel_rank = pin,
                bootstrap_room = room,
                dp_size = ranks,
                "data_parallel_rank conflicts with the bootstrap_room residue; the room stays \
                 authoritative on a disaggregated request, the pin is ignored; later conflicts \
                 on this connection are logged at debug"
            );
            Level::WARN
        } else {
            debug!(
                request_id,
                data_parallel_rank = pin,
                bootstrap_room = room,
                dp_size = ranks,
                "data_parallel_rank conflicts with the bootstrap_room residue; the room stays \
                 authoritative on a disaggregated request, the pin is ignored"
            );
            Level::DEBUG
        }
    }

    #[cfg(test)]
    pub(crate) fn noted(&self) -> bool {
        self.warned.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_connection_warns_on_its_first_yield_and_debugs_the_rest() {
        let connection = PinYieldNote::default();
        assert!(!connection.noted());
        let levels: Vec<Level> = (0..1_000)
            .map(|n| connection.log(&format!("r{n}"), 0, 7, 2))
            .collect();
        assert_eq!(levels[0], Level::WARN);
        assert!(levels[1..].iter().all(|level| *level == Level::DEBUG));
        assert!(connection.noted());
        assert_eq!(PinYieldNote::default().log("fresh", 0, 7, 2), Level::WARN);
    }
}
