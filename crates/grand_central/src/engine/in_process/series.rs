//! The series the engine keeps, as a host's scrape asks for them: the door
//! of a gateway's own process to the engine's one text writer
//! ([`Engine::render_series`](crate::engine::Engine::render_series)).

use super::InProcess;

impl InProcess {
    /// Appends the series the engine keeps to `out`, a scrape's page in
    /// the Prometheus text form. A page calls it once. The engine writes
    /// the families listed here, and no recorder of its host shows one of
    /// them: a family is this writer's or a recorder's, never both on one
    /// page. A family joins the list in its own change, which takes it
    /// off every recorder of the workspace that shows it.
    ///
    /// The admission's six, under a document that turns an admission on:
    ///
    /// - `smg_policy_admission_requests_total{admission,band,result}`, a
    ///   counter: what [`Self::admission_counts`] tells, a count of zero
    ///   too. `band` is one of the contract's four numbers, or `other`.
    ///   `result` is `passed` or `would-hold` under `log-only`, and
    ///   `passed`, `held`, `full` or `closed` under an admission that
    ///   holds requests.
    /// - `smg_policy_admission_line_use_ratio{admission,model,line}` and
    ///   `smg_policy_admission_line_workers{admission,model,line}`, two
    ///   gauges: what [`Self::admission_lines`] tells. `line` is the
    ///   line's place in its admission's list, from zero. A line that
    ///   counts no worker reads a ratio of 1: its pool has no room.
    /// - `smg_policy_admission_tickets_total{admission,band,end}`, a
    ///   counter, `smg_policy_admission_held{admission}`, a gauge, and
    ///   `smg_policy_admission_wait_seconds{admission}`, a histogram. No
    ///   ticket is issued under `log-only`, so each admission that is on
    ///   there reads zero in the three, and the histogram has the one
    ///   bucket `+Inf`. An admission that holds requests has no row of
    ///   the three yet: the engine counts no ticket's end.
    ///
    /// Each family is written once, with its `# HELP` and its `# TYPE`
    /// line ahead of its rows, and a family with no row is not written.
    /// A label's value is escaped as the format asks: a backslash, a
    /// quote and a line feed. Under a document that asks for none of the
    /// families `out` is left as it was, to the byte.
    ///
    /// The call is a scrape's, and no request's path makes it. A read
    /// that holds a lock copies its rows out under it and writes their
    /// text behind it, so no decision waits on a page's text.
    pub fn render_series(&self, out: &mut String) {
        self.in_force().spec.engine().render_series(out);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/series/tests.rs"]
mod tests;
