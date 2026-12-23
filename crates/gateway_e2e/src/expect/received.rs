use std::collections::BTreeMap;

use crate::{
    cell::{Bound, CallCounts},
    script::Seen,
};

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

pub(super) fn calls(want: &CallCounts, seen: &Seen, findings: &mut Vec<String>) {
    let method = want.method.as_str();
    for (worker, bound) in &want.worker {
        match seen.calls.get(worker).and_then(|map| map.get(method)) {
            Some(&count) if bound.holds(count) => {}
            Some(&count) => findings.push(format!(
                "`{worker}` counted {count} `{method}` call(s), where the cell expects {bound}"
            )),
            None => findings.push(format!("`{worker}` gave no `{method}` call count")),
        }
    }
}
