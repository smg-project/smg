//! The series the engine keeps, as a host's scrape asks for them: the door
//! of a gateway's own process to the engine's one text writer
//! ([`Engine::render_series`](crate::engine::Engine::render_series)).

use std::sync::atomic::Ordering;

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
    ///   `result` is `passed` or `would-hold` under `count-only`, and
    ///   `passed`, `held`, `full` or `closed` under an admission that
    ///   holds requests.
    /// -
    ///   `smg_policy_admission_load_limit_use_ratio{admission,model,load_limit}`
    ///   and
    ///   `smg_policy_admission_load_limit_workers{admission,model,load_limit}`,
    ///   two gauges: what [`Self::admission_load_limits`] tells.
    ///   `load_limit` is the load limit's place in its admission's list,
    ///   from zero. A load limit that counts no worker reads a ratio of 1:
    ///   its pool has no room. A load limit of the encoders whose pool
    ///   holds no list with a worker reads 0: it closes nothing.
    /// - `smg_policy_admission_tickets_total{admission,band,end}`, a
    ///   counter: the tickets that ended, one end a ticket. `end` is
    ///   `turn` where the ask that followed the ticket's turn took it up,
    ///   `waited` where its longest wait passed, `closed` where it was on
    ///   file at [`Self::close_admission`], a turn not yet taken up too,
    ///   `client` where its host gave it up ([`Self::give_up`]), and
    ///   `abandoned` where no ask took its turn up within the turn's
    ///   bound. An admission whose entries of `bands` state a
    ///   `starvation_threshold_ms` writes a sixth end, `aged`: a taken-up
    ///   turn that came to its ticket starved, in the place of `turn`. A
    ///   band keeps its rows behind a spec whose range leaves it out,
    ///   where a ticket of it ended.
    /// - `smg_policy_admission_held{admission}`, a gauge: the tickets
    ///   that wait now, the count the admission's `queue_size` bounds, or
    ///   two such counts in a host under a controller (below). A ticket
    ///   whose turn came is not in it, taken up or not.
    /// - `smg_policy_admission_wait_seconds{admission}`, a histogram: one
    ///   wait a ticket, told at its end, from its issue to the instant
    ///   its waiting ended. Its bounds are 0.01, 0.05, 0.1, 0.5, 1, 5,
    ///   10, 30, 60, 300, 900 and 3600 seconds, with `+Inf` behind them,
    ///   and its count is the sum of the tickets' rows.
    ///
    ///   No ticket is issued under `count-only`, so the three count nothing
    ///   more there. They read zero where the admission's name never held
    ///   a request. A spec that turns an admission from `enforce` to
    ///   `count-only` keeps what the name counted, and each ticket it frees
    ///   counts as a `turn`.
    ///
    ///   A host under a controller holds a request whose first ask got no
    ///   answer on a ticket of its own (`Asked::place`, under the feature
    ///   `follower`), and counts it whole. Among the requests it is
    ///   `held` at the ticket's issue, or `full` or `closed` where it is
    ///   shed there. The ticket has one end with its wait, and the gauge
    ///   counts it while it waits, beside the engine's own: `queue_size`
    ///   bounds each of the two counts, so the gauge can read up to twice
    ///   that. Its end is `turn` where its controller's answer takes its
    ///   place, a pick, a shed and a ticket alike, and where its host's
    ///   engine decides the request for an ask that no later one mends.
    ///   That engine's answer counts nothing more among the requests
    ///   under `enforce`, and a ticket it then issues counts as a ticket
    ///   alone. So it is where the engine decides the request later,
    ///   behind a ticket of its controller's that took the own ticket's
    ///   place, or one that follows that ticket. A controller's ticket
    ///   that takes the place of a ticket the engine issued keeps
    ///   nothing: the engine counts that request again where it later
    ///   decides it. A spec that turns the admission to `count-only` while
    ///   the own ticket waits counts the request by its own mode, as it
    ///   counts one on the engine's own ticket. The own ticket is never
    ///   `abandoned`. Its controller counts the request once a frame:
    ///   again where a new frame leaves.
    ///
    /// A limit's three, under a document whose admission that is on states
    /// a limit:
    ///
    /// -
    ///   `smg_policy_admission_rate_limit_requests_total{admission,rate_limit,result,amount}`,
    ///   a counter: the requests at their first decision by the limit's
    ///   answer, a count of zero too. `rate_limit` is the limit's place in
    ///   its admission's list, from zero. `result` is `passed`, `refused`,
    ///   `would-refuse`, `no-tenant` or `past-bound`. No limit refuses a
    ///   request under `count-only`, so `refused` reads zero. A count goes on
    ///   across an applied document where the limit at that place of the
    ///   admission's list counts by the same key, and states a kind of
    ///   token as it did or none as it did. A limit that gains its first
    ///   kind, or loses its last, counts from zero.
    ///
    ///   `amount` names the first amount that had no room for the
    ///   request, under `refused` and `would-refuse`: `requests`,
    ///   `tokens`, `output_tokens`, `uncached_tokens` or `cached_tokens`,
    ///   a row for each amount the limit states, and for one that it
    ///   counted under a document before. Their sum is the
    ///   result's count. A row of another result bears no such label.
    /// - `smg_policy_admission_rate_limit_counters{admission,rate_limit}`,
    ///   a gauge: the counters the limit holds now. A limit by admission
    ///   holds one, and a limit by tenant one for each tenant whose budget
    ///   is not full again, 65,536 at the most.
    /// -
    ///   `smg_policy_admission_rate_limit_tokens_total{admission,rate_limit,kind}`,
    ///   a counter: the tokens of the requests the limit charged, as their
    ///   good ends told them. `kind` is `uncached`, `cached` or `output`. A
    ///   limit that states a kind of token has the three rows, a count of
    ///   zero too, and a limit that states none has no row. An end that
    ///   states no count adds nothing, and an end that states its output
    ///   alone adds to `output`. A count goes on across an applied document
    ///   as the limit's counters do.
    ///
    /// One more, under a document that states a tenant's highest band
    /// (`tenants`), with an admission or with none:
    ///
    /// - `smg_policy_tenant_priority_cut_total`, a counter with no label:
    ///   the requests whose stated band stood over the highest band of
    ///   their tenant, a count of zero too. A request is counted once, at
    ///   its first decision: a retry, a request that states a ticket, an
    ///   ask made again and a pair's decode decided again count nothing.
    ///   The count is the engine's own, for its life, so it goes on
    ///   across the documents put in force. A host under a controller
    ///   counts the requests it decides or holds itself, and its
    ///   controller counts each first frame it decides. A request that
    ///   the host places behind a pick it gave up counts nothing there:
    ///   its controller judged that request.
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
        engine.render_tenant_cuts(self.band_cuts.load(Ordering::Relaxed), out);
        if engine.admitted().is_none() {
            return;
        }
        let waiting = self.tickets.waiting();
        // A host under a controller files the tickets it minted itself
        // beside the engine's own: the gauge reads both.
        #[cfg(feature = "follower")]
        let waiting = self.asked_waiting(waiting);
        engine.render_series(&waiting, out);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/series/tests.rs"]
mod tests;
