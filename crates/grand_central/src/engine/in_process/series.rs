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
    ///   counter: the tickets that ended, one end a ticket. `end` is
    ///   `turn` where the ask that followed the ticket's turn took it up,
    ///   `waited` where its longest wait passed, `closed` where it was on
    ///   file at [`Self::close_admission`], a turn not yet taken up too,
    ///   `client` where its host gave it up ([`Self::give_up`]), and
    ///   `abandoned` where no ask took its turn up within the turn's
    ///   bound. A band keeps its rows behind a
    ///   spec whose range leaves it out, where a ticket of it ended.
    /// - `smg_policy_admission_held{admission}`, a gauge: the tickets
    ///   that wait now, the count the admission's `queue_size` bounds. A
    ///   ticket whose turn came is not in it, taken up or not.
    /// - `smg_policy_admission_wait_seconds{admission}`, a histogram: one
    ///   wait a ticket, told at its end, from its issue to the instant
    ///   its waiting ended. Its bounds are 0.01, 0.05, 0.1, 0.5, 1, 5,
    ///   10, 30, 60, 300, 900 and 3600 seconds, with `+Inf` behind them,
    ///   and its count is the sum of the tickets' rows.
    ///
    ///   No ticket is issued under `log-only`, so the three count nothing
    ///   more there. They read zero where the admission's name never held
    ///   a request. A spec that turns an admission from `enforce` to
    ///   `log-only` keeps what the name counted, and each ticket it frees
    ///   counts as a `turn`.
    ///
    /// A limit's two, under a document whose admission that is on states
    /// a limit:
    ///
    /// - `smg_policy_admission_limit_requests_total{admission,limit,result}`,
    ///   a counter: the requests at their first decision by the limit's
    ///   answer, a count of zero too. `limit` is the limit's place in its
    ///   admission's list, from zero. `result` is `passed`, `refused`,
    ///   `would-refuse`, `no-tenant` or `past-bound`. No limit refuses a
    ///   request under `log-only`, so `refused` reads zero. A count goes
    ///   on across an applied document where the limit at that place of
    ///   the admission's list counts by the same key.
    /// - `smg_policy_admission_limit_counters{admission,limit}`, a gauge:
    ///   the counters the limit holds now. A limit by admission holds
    ///   one, and a limit by tenant one for each tenant whose budget is
    ///   not full again, 65,536 at the most.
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
        let document = self.in_force();
        let engine = document.spec.engine();
        if engine.admitted().is_none() {
            return;
        }
        engine.render_series(&self.tickets.waiting(), out);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/series/tests.rs"]
mod tests;
