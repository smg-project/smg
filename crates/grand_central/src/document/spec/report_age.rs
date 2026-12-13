//! Load reports that can go stale between polls.

use std::time::Duration;

use super::{AdmissionLoadLimit, PolicySpec};
use crate::stages::cost_terms::CostTerm;

impl AdmissionLoadLimit {
    fn uses_load_term(&self) -> bool {
        self.metrics
            .iter()
            .filter_map(|metric| CostTerm::named(&metric.name))
            .any(CostTerm::reads_load)
    }
}

impl PolicySpec {
    /// One warning per active limit with a `load.` term when `view.max_report_age_ms`
    /// is at or below the host's default poll interval, before worker group overrides.
    #[must_use]
    pub fn load_limit_age_warnings(&self, poll_interval: Duration) -> Vec<String> {
        let age = self.view.max_report_age_ms;
        let Some(age_ms) = age.filter(|&ms| Duration::from_millis(ms) <= poll_interval) else {
            return Vec::new();
        };
        let poll_ms = poll_interval.as_millis();
        let mut warnings = Vec::new();
        for (name, admission) in &self.admissions {
            if !self.names_admission(name) {
                continue;
            }
            for (role, index, limit) in admission.load_limits_listed() {
                if limit.uses_load_term() {
                    warnings.push(format!(
                        "admissions.{name}.load_limits.{role}[{index}] may count no workers between \
                         polls. view.max_report_age_ms ({age_ms} ms) is at or below the default \
                         load poll interval of {poll_ms} ms. Allow for worker group overrides. \
                         Poll more often or set the age above the longest gap between reports \
                         from any worker in the pool."
                    ));
                }
            }
        }
        warnings
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/document/spec/report_age/tests.rs"]
mod tests;
