//! M3 limits the proportion of tiny packets. M3.1-Flash allows any number alongside at least
//! one 5–200 character packet and no larger ones in each measured distribution.

use std::time::Duration;

use crate::routers::common::sse_rechunk::{FlushTiming, RechunkPolicy};

pub(super) const RECHUNK: RechunkPolicy = RechunkPolicy {
    slice_chars: 160,
    emit_threshold: 80,
    min_tail_chars: 5,
    flush: FlushTiming::Idle(Duration::from_millis(250)),
};
