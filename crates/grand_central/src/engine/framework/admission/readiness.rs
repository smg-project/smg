//! Which workers can hold up a queue for lack of a first report.

use super::{super::RequestMatch, Engine, LoadLimits, Phase, Role};

impl Engine {
    pub(crate) fn report_labels(&self, model: &str, role: Role) -> Option<u64> {
        let (phase, pool) = match role {
            Role::Single => (Phase::Single, 0),
            Role::Prefill => (Phase::Prefill, 0),
            Role::Decode => (Phase::Prefill, 1),
            Role::Encode => (Phase::Prefill, LoadLimits::ENCODERS),
        };
        let (index, _, labels) = self.admission_for(model, phase)?;
        let admitted = self.admitted()?;
        let bands = admitted.report_bands(index, pool)?;
        // Pool zero is either a single worker or a prefill, according to the plan.
        if !self.plan_places(model, phase) {
            return None;
        }
        if !self.matches_requests() {
            return Some(labels);
        }
        let all = RequestMatch::default();
        let mut earlier = Vec::new();
        let places = self.admission_bindings(model, phase);
        for (at, (_, asks)) in places.zip(self.takers(model, phase)) {
            let asks = asks.unwrap_or(&all);
            if admitted.of_binding(at) == Some(index) && asks.reaches_queue(bands, &earlier) {
                return Some(labels);
            }
            earlier.push(asks);
        }
        None
    }
}

impl RequestMatch {
    fn reaches_queue(&self, (low, high): (i32, i32), earlier: &[&Self]) -> bool {
        let (min, max) = self.priority.unwrap_or((low, high));
        let (mut first, last) = (low.max(min), high.min(max));
        if first > last {
            return false;
        }
        // An earlier binding consumes a priority only if it takes every such request.
        let mut taken: Vec<_> = earlier
            .iter()
            .filter(|other| other.covers_other_fields(self))
            .map(|other| other.priority.unwrap_or((low, high)))
            .collect();
        taken.sort_unstable();
        for (start, end) in taken {
            if start > first {
                break;
            }
            if end >= last {
                return false;
            }
            first = first.max(end + 1);
        }
        true
    }

    fn covers_other_fields(&self, later: &Self) -> bool {
        let covers = |own: Option<(u32, u32)>, other: Option<(u32, u32)>| {
            let (min, max) = other.unwrap_or((0, u32::MAX));
            own.is_none_or(|(low, high)| low <= min && high >= max)
        };
        covers(self.prompt_size, later.prompt_size)
            && covers(self.uncached, later.uncached)
            && (self.tenant.is_none() || self.tenant == later.tenant)
            && (self.header.is_none() || self.header == later.header)
    }
}
