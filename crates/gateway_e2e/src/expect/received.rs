//! A `received` entry: each worker's own count of the gateway's requests.

use std::collections::BTreeMap;

use crate::{cell::Bound, script::Seen};

/// Each worker's own count of the gateway's requests against the cell's.
pub(super) fn received(counts: &BTreeMap<String, Bound>, seen: &Seen, findings: &mut Vec<String>) {
    for (worker, bound) in counts {
        match seen.received.get(worker) {
            Some(count) if bound.holds(*count) => {}
            Some(count) => findings.push(format!(
                "`{worker}` says it received {count} requests of the gateway, where the cell expects {bound}"
            )),
            None => findings.push(format!("`{worker}` gave no count of its requests")),
        }
    }
}
