//! MiniMax's stream-QoS contract bounds each SSE event's delta (almost none under five or over two
//! hundred characters), so a chat stream is re-sliced on its way out.

use std::time::Duration;

use crate::routers::common::sse_rechunk::{FlushTiming, RechunkPolicy};

pub(super) const RECHUNK: RechunkPolicy = RechunkPolicy {
    slice_chars: 160,
    emit_threshold: 80,
    min_tail_chars: 5,
    flush: FlushTiming::Idle(Duration::from_millis(250)),
};
