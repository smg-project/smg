//! The parts an engine keeps booked, as the cases of a hold read them.

use super::Admitted;

/// How many parts stand booked under the engine. A case of the hold reads
/// it to hold that no booking outlives its request's last word.
pub(crate) fn booked(admitted: &Admitted) -> usize {
    let shards = admitted.bookings.0.iter();
    shards.map(|kept| kept.lock().len()).sum()
}
