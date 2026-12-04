//! The parts an engine keeps booked, as the cases of a hold read them.

use super::Admitted;

/// How many parts stand booked under the engine: the records that book a
/// pool. A case of the hold reads it to hold that no booking outlives its
/// request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let mut parts = 0;
    for kept in &admitted.bookings.0 {
        let kept = kept.lock();
        parts += kept.values().filter(|booking| booking.pools != 0).count();
    }
    parts
}

/// How many records the engine keeps of its bookings, those that book no
/// pool too: a pair that a decode call asked keeps its record off the
/// lines until its next word. A case of the hold reads it to hold that no
/// record outlives its pair.
pub(crate) fn records(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().len()).sum()
}
