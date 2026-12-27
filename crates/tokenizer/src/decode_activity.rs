//! Process-lifetime counts of incremental decodes that found the decoder chain rewrote emitted text
//! and streamed the remainder instead of failing; never reset.

use std::sync::atomic::{AtomicU64, Ordering};

static BYTE_RUN: AtomicU64 = AtomicU64::new(0);
static DECODER: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Per-thread counts, `[byte_run, decoder]`: the harness runs each test on its own thread,
    /// while the process-wide totals add up every test of the binary.
    static THREAD_RECOVERIES: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

pub(crate) fn note_prefix_mismatch(byte_run: bool) {
    let counter = if byte_run { &BYTE_RUN } else { &DECODER };
    counter.fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    THREAD_RECOVERIES.with(|cell| {
        let mut counts = cell.get();
        counts[if byte_run { 0 } else { 1 }] += 1;
        cell.set(counts);
    });
}

/// Cumulative recoveries of one kind across all tokenizer instances.
#[derive(Debug, Clone, Copy)]
pub struct DecodeActivityStats {
    pub kind: &'static str,
    pub prefix_mismatches: u64,
}

/// Process-lifetime recoveries of the `byte_run` and `decoder` kinds, counting activity from
/// before a metrics recorder exists.
pub fn decode_activity_stats() -> [DecodeActivityStats; 2] {
    [("byte_run", &BYTE_RUN), ("decoder", &DECODER)].map(|(kind, counter)| DecodeActivityStats {
        kind,
        prefix_mismatches: counter.load(Ordering::Relaxed),
    })
}

#[cfg(test)]
pub(crate) fn thread_decode_activity_stats() -> [DecodeActivityStats; 2] {
    let [byte_run, decoder] = THREAD_RECOVERIES.with(std::cell::Cell::get);
    [("byte_run", byte_run), ("decoder", decoder)].map(|(kind, prefix_mismatches)| {
        DecodeActivityStats {
            kind,
            prefix_mismatches,
        }
    })
}
