//! The engine's series as the text a scrape reads.
//!
//! An engine keeps what some of its steps count, and a host's scrape reads
//! it. This module writes that read in the Prometheus text form
//! ([`Engine::render_series`]), so a family is named once, here, for every
//! host that serves a scrape: a host appends the text to its page and
//! keeps no series of these families. The spec's two are named twice:
//! the crate's controller keeps them in its recorder too, for the spec
//! its source keeps, and its page appends the other families alone. The
//! door of a gateway's own process is
//! [`InProcess::render_series`](crate::engine::InProcess::render_series),
//! whose doc lists the families.
//!
//! The text is written and not handed to a host's recorder for one reason:
//! a row is labelled by what a document names (an admission, a model, a
//! load limit's place), and a row whose name leaves the document must leave the
//! page. A recorder keeps a series it was handed once.
//!
//! No request reads this module. An engine whose document asks for none of
//! the admissions' and the tenants' families writes none of them. Three
//! writers stand under every document: [`render_spec`] writes the spec's
//! two, [`render_hosts`] the count of hosts that the engine's host
//! stated, and [`Engine::render_sheds`] the sheds an engine answered,
//! which is nothing until the first shed is counted.

use std::{borrow::Cow, fmt::Write as _, sync::Arc};

use super::{
    admission::{
        self, AdmissionCount, AdmissionResult, PutOutCount, TicketCounts, WAIT_BOUNDS_MICROS,
    },
    limits::{Counts, KINDS, RESULTS},
    Engine,
};
use crate::engine::decision::ShedReason;

/// Requests of a held band by their first answer, by `admission`, `band`
/// and `result`.
const REQUESTS: Family = Family {
    name: "smg_policy_admission_requests_total",
    kind: "counter",
    help: "Requests of a held band by their first answer.",
};
/// Tickets by their end, by `admission`, `band` and `end`.
const TICKETS: Family = Family {
    name: "smg_policy_admission_tickets_total",
    kind: "counter",
    help: "Tickets by their end.",
};
/// Placed requests that an arrival put out, ahead of their first byte or
/// behind it, by `admission`, by their own `band` and by the band of that
/// arrival, `by_band`: under a queue that says `can_preempt`.
const PREEMPTED: Family = Family {
    name: "smg_policy_admission_preempted_total",
    kind: "counter",
    help: "Placed requests that an arrival put out.",
};
/// The tickets an admission holds now: those that wait, the count its
/// cap bounds. A ticket whose turn came is not in it, taken up or not.
const HELD: Family = Family {
    name: "smg_policy_admission_held",
    kind: "gauge",
    help: "The tickets held now.",
};
/// How long a ticket waited, in seconds: one wait a ticket, told at its
/// end, by the bounds of [`WAIT_BOUNDS`].
const WAIT: Family = Family {
    name: "smg_policy_admission_wait_seconds",
    kind: "histogram",
    help: "How long a ticket waited.",
};
/// The summed load of the workers that a load limit counts in one model's
/// pool over their summed limits, by `admission`, `model`, `role` and
/// `load_limit`, its index in the role's list. No request is judged by it.
const LOAD_LIMIT_USE: Family = Family {
    name: "smg_policy_admission_load_limit_use_ratio",
    kind: "gauge",
    help: "The summed load of the workers that a load limit counts, over their summed limits. Each worker is judged by itself, so a value under 1 does not say that every worker has capacity. An encoders' load limit with no list that holds a worker reads 0.",
};
/// The workers a load limit counts in that pool.
const LOAD_LIMIT_WORKERS: Family = Family {
    name: "smg_policy_admission_load_limit_workers",
    kind: "gauge",
    help: "The workers a load limit counts. Zero says its reports are stale.",
};
/// Those of a load limit's workers that state no running window where the load limit reads it.
const LOAD_LIMIT_WITHOUT_WINDOW: Family = Family {
    name: "smg_policy_admission_load_limit_workers_without_window",
    kind: "gauge",
    help: "The workers a load limit counts that state no running window. Each always has capacity, and the use ratio leaves it out.",
};
/// Requests at their first decision by a limit's answer, by `admission`,
/// `rate_limit` and `result`, and under a refusal's two results by `amount`
/// too: the first amount that had no room.
const LIMIT_REQUESTS: Family = Family {
    name: "smg_policy_admission_rate_limit_requests_total",
    kind: "counter",
    help: "Requests at their first decision, by a rate limit's answer.",
};
/// The counters a limit holds now, by `admission` and `rate_limit`.
const LIMIT_COUNTERS: Family = Family {
    name: "smg_policy_admission_rate_limit_counters",
    kind: "gauge",
    help: "The counters a rate limit holds now.",
};
/// The tokens of the requests a limit charged, as their good ends told
/// them, by `admission`, `rate_limit` and `kind`: under a limit that states a
/// kind of token.
const LIMIT_TOKENS: Family = Family {
    name: "smg_policy_admission_rate_limit_tokens_total",
    kind: "counter",
    help: "Tokens of a rate limit's charged requests at their ends, by kind.",
};
/// Requests whose stated priority band stood over the highest band of
/// their tenant (`tenants`), each at its first decision. No label: a
/// document may name 1,024 tenants.
const TENANT_CUTS: Family = Family {
    name: "smg_policy_tenant_priority_cut_total",
    kind: "counter",
    help: "Requests whose stated priority band was cut to their tenant's highest.",
};
/// The generation of the policy spec an engine in its host's own process
/// runs. No label. The number is that engine's own: under a controller it
/// is no number of the controller's. The name is the one a controller's
/// recorder writes of the spec its source keeps, and a scrape's own labels
/// tell the two rows apart.
const SPEC: Family = Family {
    name: "smg_policy_spec_generation",
    kind: "gauge",
    help: "The generation of the policy spec the engine runs.",
};
/// The policy spec documents such an engine was handed, by `result`:
/// `applied` where it put one in force, its start's among them, and
/// `rejected` where one was refused and the document that stood was kept.
/// A controller's recorder writes this name too, of its source's documents.
const SPEC_APPLIES: Family = Family {
    name: "smg_policy_spec_apply_total",
    kind: "counter",
    help: "Policy spec documents handed to the engine, by result (applied, rejected).",
};
/// The count of hosts that decide alone under one spec, as the engine's
/// host stated it last: what an admission's `share: auto` divides by in
/// this program. Zero while the host stated none.
const HOSTS: Family = Family {
    name: "smg_policy_hosts",
    kind: "gauge",
    help:
        "Hosts deciding alone under the policy spec, as last stated to the engine (0: none stated).",
};
/// How long the policy spec in force waited for its first count of hosts under `share: auto`,
/// in seconds, as the engine's upkeep measured it.
const HOSTS_WAIT: Family = Family {
    name: "smg_policy_hosts_wait_seconds",
    kind: "gauge",
    help: "How long the policy spec in force waited, or has waited so far, for a first count of hosts (0: it never waited).",
};
/// The sheds an engine answered, by `reason` and `name`: why the request
/// was shed ([`shed_reason`]), and the stage or the check that stopped its
/// decision. No label names a model, a binding or a tenant.
const SHEDS: Family = Family {
    name: "smg_policy_sheds_total",
    kind: "counter",
    help: "Sheds answered, by reason and by the stage or check that stopped the decision.",
};
/// The requests a host placed in its controller's stead, by [`crate::engine::ByHost`].
#[cfg(feature = "follower")]
const PLACED_WITHOUT_CONTROLLER: Family = Family {
    name: "smg_policy_placed_without_controller_total",
    kind: "counter",
    help: "Requests a gateway under a controller placed by itself, by why.",
};

/// A shed's reason as [`SHEDS`] labels it: lower case, as the page's other
/// labels read. The contract's own words for a reason stand on the wire and
/// in an explanation, and are not these. Every reason is named here: one
/// added to the enum does not build until it takes a word.
const fn shed_reason(reason: ShedReason) -> &'static str {
    match reason {
        ShedReason::Saturated => "saturated",
        ShedReason::FlowLimit => "flow-limit",
        ShedReason::NoEndpoints => "no-endpoints",
        ShedReason::PolicyDeclined => "policy-declined",
        ShedReason::Deadline => "deadline",
    }
}

/// The ends of a ticket, as [`TICKETS`] labels them, in the order the
/// engine counts them by ([`admission::TicketEnd`]).
const ENDS: [&str; admission::ENDS] = ["turn", "waited", "closed", "client", "abandoned", "aged"];

/// The upper bounds of the wait's buckets in seconds, as [`WAIT`] labels
/// them: the engine's own, one for one ([`WAIT_BOUNDS_MICROS`]). The last
/// bucket, `+Inf`, stands behind them.
const WAIT_BOUNDS: [&str; WAIT_BOUNDS_MICROS.len()] = [
    "0.01", "0.05", "0.1", "0.5", "1", "5", "10", "30", "60", "300", "900", "3600",
];

/// A family of the page: its name, its kind and its one line of help.
struct Family {
    name: &'static str,
    kind: &'static str,
    help: &'static str,
}

impl Engine {
    /// Appends the family of the requests whose band was cut to their
    /// tenant's highest ([`TENANT_CUTS`]) to `out`: its two head lines and
    /// its one row, `count`. The count is its caller's: the engine over
    /// worker lists keeps it for its life, across documents. An engine
    /// whose document states no such band (`tenants`) leaves `out` as it
    /// was.
    pub(crate) fn render_tenant_cuts(&self, count: u64, out: &mut String) {
        let Family { name, kind, help } = TENANT_CUTS;
        if self.cuts_bands() {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
            let _ = writeln!(out, "{name} {count}");
        }
    }

    /// Appends the family of the sheds an engine answered ([`SHEDS`]) to
    /// `out`: its two head lines, and a row for each of `sheds`, a count
    /// with its reason and its name. The counts are its caller's: the
    /// engine over worker lists keeps them for its life, across documents,
    /// and tells the ones that stand above zero. With no count told `out`
    /// is left as it was.
    pub(crate) fn render_sheds(sheds: &[(ShedReason, &str, u64)], out: &mut String) {
        if sheds.is_empty() {
            return;
        }
        let Family { name, kind, help } = SHEDS;
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        for &(reason, stage, count) in sheds {
            let (reason, stage) = (shed_reason(reason), escaped(stage));
            let _ = writeln!(
                out,
                "{name}{{reason=\"{reason}\",name=\"{stage}\"}} {count}"
            );
        }
    }

    /// Appends [`PLACED_WITHOUT_CONTROLLER`]'s rows above zero to `out`.
    #[cfg(feature = "follower")]
    pub(crate) fn render_placed_without_controller(rows: &[(&str, u64)], out: &mut String) {
        if rows.iter().all(|&(_, count)| count == 0) {
            return;
        }
        let Family { name, kind, help } = PLACED_WITHOUT_CONTROLLER;
        let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
        for &(reason, count) in rows.iter().filter(|&&(_, count)| count > 0) {
            let _ = writeln!(out, "{name}{{reason=\"{reason}\"}} {count}");
        }
    }

    /// Appends the series this engine keeps to `out`, a scrape's page in
    /// the Prometheus text form: the one body of every host's page. The
    /// families and their labels are listed where a gateway's own process
    /// asks for them
    /// ([`InProcess::render_series`](crate::engine::InProcess::render_series)).
    ///
    /// `waiting` are the tickets that wait now, by admission: the engine
    /// counts a ticket's end and its host's process files the tickets, so
    /// the door hands the file's read in. An admission it does not name
    /// holds none.
    ///
    /// An engine whose document asks for none of the families leaves
    /// `out` as it was. A load limit is read under the lock the load limits are
    /// restated under, so its names are copied there and its text is
    /// written behind the lock: no decision waits on a page's text.
    pub(crate) fn render_series(&self, waiting: &[(Arc<str>, u32)], out: &mut String) {
        let Some(admitted) = self.admitted() else {
            return;
        };
        let mut text = Text::default();
        admitted.counts(|count| text.count(&count));
        admitted.tickets(|tickets| {
            let held = waiting
                .iter()
                .find(|(name, _)| **name == *tickets.admission);
            text.tickets(&tickets, held.map_or(0, |(_, waiting)| *waiting));
        });
        let mut load_limits = Vec::new();
        admitted.uses_told(|load_limit, idle| {
            let names = (
                load_limit.admission.to_owned(),
                load_limit.model.to_owned(),
                load_limit.role.to_owned(),
            );
            let workers = (load_limit.workers, load_limit.without_window);
            // A load limit of the encoders that closes nothing reads 0, and so
            // does one whose every counted worker states no window.
            let ratio = if idle || (workers.0 > 0 && workers.0 == workers.1) {
                0.0
            } else {
                ratio(load_limit.used, load_limit.ceiling)
            };
            load_limits.push((names, load_limit.load_limit, ratio, workers));
        });
        for ((admission, model, role), load_limit, ratio, workers) in &load_limits {
            text.load_limit((admission, model, role, *load_limit), *ratio, *workers);
        }
        admitted.limit_counts(|admission, limit, counts| {
            text.limit((admission, limit), counts);
        });
        admitted.put_outs(|put_out| text.put_out(&put_out));
        text.write(out);
    }
}

/// Appends the two families of the spec an engine in its host's own
/// process runs to `out` ([`SPEC`], [`SPEC_APPLIES`]): each with its two
/// head lines, then the gauge's one row and the counter's two, a count of
/// zero too. The numbers are its caller's: the engine over worker lists
/// keeps the two counts for its life, across the documents put in force.
pub(crate) fn render_spec(generation: u64, applied: u64, rejected: u64, out: &mut String) {
    let Family { name, kind, help } = SPEC;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {generation}");
    let Family { name, kind, help } = SPEC_APPLIES;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name}{{result=\"applied\"}} {applied}");
    let _ = writeln!(out, "{name}{{result=\"rejected\"}} {rejected}");
}

/// Appends the family of the count of hosts to `out` ([`HOSTS`]): its two
/// head lines and its one row, `hosts`, a zero too. The count is its
/// caller's: the engine over worker lists keeps the one its host stated
/// last.
pub(crate) fn render_hosts(hosts: u32, waited_micros: u64, out: &mut String) {
    let Family { name, kind, help } = HOSTS;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {hosts}");
    let Family { name, kind, help } = HOSTS_WAIT;
    let seconds = waited_micros as f64 / 1_000_000.0;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {seconds}");
}

/// The summed load of a load limit's workers over their summed limits. A
/// load limit that counts no worker has no limit to stand under: it reads
/// 1. A load limit of the encoders that closes nothing is not read here:
/// its caller writes 0 for it ([`Engine::render_series`]).
fn ratio(used: f64, ceiling: f64) -> f64 {
    if ceiling > 0.0 {
        used / ceiling
    } else {
        1.0
    }
}

/// The rows of the admission's ten families as they are told, a family
/// a text.
#[derive(Default)]
struct Text {
    requests: String,
    tickets: String,
    held: String,
    wait: String,
    load_limit_use: String,
    load_limit_workers: String,
    load_limit_without_window: String,
    limit_requests: String,
    limit_counters: String,
    limit_tokens: String,
    preempted: String,
}

impl Text {
    /// One pair of bands of the requests that an arrival put out: its row,
    /// by the request's band and by the arrival's.
    fn put_out(&mut self, put_out: &PutOutCount<'_>) {
        let admission = escaped(put_out.admission);
        let (band, by) = (band_label(put_out.band), band_label(put_out.by));
        let name = PREEMPTED.name;
        let _ = writeln!(
            self.preempted,
            "{name}{{admission=\"{admission}\",band=\"{band}\",by_band=\"{by}\"}} {}",
            put_out.count
        );
    }

    /// One count: its row of the requests, by the answer's name.
    fn count(&mut self, count: &AdmissionCount<'_>) {
        let admission = escaped(count.admission);
        let band = band_label(count.band);
        let result = match count.result {
            AdmissionResult::Passed => "passed",
            AdmissionResult::WouldHold => "would-hold",
            AdmissionResult::Held => "held",
            AdmissionResult::Full => "full",
            AdmissionResult::Closed => "closed",
            AdmissionResult::BandFull => "band-full",
        };
        let name = REQUESTS.name;
        let _ = writeln!(
            self.requests,
            "{name}{{admission=\"{admission}\",band=\"{band}\",result=\"{result}\"}} {}",
            count.count
        );
    }

    /// One admission's tickets: a row for each end of each band told, the
    /// `waiting` tickets it holds now, and the histogram of the waits. A
    /// bucket counts the waits at or under its bound, so the cells are
    /// summed upward, and the last sum is the histogram's count: as many
    /// waits as ends, one a ticket.
    ///
    /// Under `count-only` no ticket is issued, so the rows count nothing
    /// more there: they read zero where the admission's name never held a
    /// request, and what the name counted where it did.
    ///
    /// The end `aged` is an ageing admission's ([`TicketCounts::ages`]).
    /// An admission whose document states no such word writes the rows it
    /// wrote without it, and that end only where its name counted one
    /// under an earlier document.
    fn tickets(&mut self, tickets: &TicketCounts<'_>, waiting: u32) {
        let admission = escaped(tickets.admission);
        let name = TICKETS.name;
        for (band, ended) in tickets.ended.iter().flatten() {
            let band = band_label(*band);
            for (at, (end, count)) in ENDS.iter().zip(ended).enumerate() {
                let aged = at == admission::TicketEnd::Aged as usize;
                if aged && !tickets.ages && *count == 0 {
                    continue;
                }
                let _ = writeln!(
                    self.tickets,
                    "{name}{{admission=\"{admission}\",band=\"{band}\",end=\"{end}\"}} {count}"
                );
            }
        }
        let (held, wait) = (HELD.name, WAIT.name);
        let _ = writeln!(self.held, "{held}{{admission=\"{admission}\"}} {waiting}");
        let mut under = 0_u64;
        let bounds = WAIT_BOUNDS.iter().copied().chain(["+Inf"]);
        for (bound, count) in bounds.zip(tickets.waits) {
            under += count;
            let _ = writeln!(
                self.wait,
                "{wait}_bucket{{admission=\"{admission}\",le=\"{bound}\"}} {under}"
            );
        }
        let seconds = tickets.waited_micros as f64 / 1_000_000.0;
        let _ = writeln!(
            self.wait,
            "{wait}_sum{{admission=\"{admission}\"}} {seconds}\n{wait}_count{{admission=\"{admission}\"}} {under}"
        );
    }

    /// One load limit as it stands, by its admission, its model and its place:
    /// its use over its ceiling, and the workers it counts.
    fn load_limit(
        &mut self,
        (admission, model, role, load_limit): (&str, &str, &str, usize),
        ratio: f64,
        (workers, without_window): (u32, u32),
    ) {
        let labels = format!(
            "{{admission=\"{}\",model=\"{}\",role=\"{role}\",load_limit=\"{load_limit}\"}}",
            escaped(admission),
            escaped(model)
        );
        let (load_limit_use, load_limit_workers) = (LOAD_LIMIT_USE.name, LOAD_LIMIT_WORKERS.name);
        let _ = writeln!(self.load_limit_use, "{load_limit_use}{labels} {ratio}");
        let _ = writeln!(
            self.load_limit_workers,
            "{load_limit_workers}{labels} {workers}"
        );
        let without = LOAD_LIMIT_WITHOUT_WINDOW.name;
        let _ = writeln!(
            self.load_limit_without_window,
            "{without}{labels} {without_window}"
        );
    }

    /// One limit as it stands, by its admission and its place in that
    /// one's list: a row of the requests for each result a limit counts,
    /// a count of zero too, and the counters it holds.
    ///
    /// A refusal's two results, `refused` and `would-refuse`, are told by
    /// the first amount that had no room: a row for each amount the limit
    /// states or holds a count under, under the label `amount`
    /// ([`Counts::by_amount`]). Every other result names no amount, and
    /// its row bears no such label: a scrape reads a label that is not
    /// written as an empty one.
    ///
    /// A limit that states a kind of token has three rows more: the tokens
    /// its ends told, by `kind` ([`Counts::told`]). A limit that states
    /// none counts no token by kind, and has no such row.
    fn limit(&mut self, (admission, limit): (&str, usize), counts: &Counts) {
        let admission = escaped(admission);
        let (requests, held) = (LIMIT_REQUESTS.name, LIMIT_COUNTERS.name);
        for (place, (result, count)) in RESULTS.into_iter().zip(counts.results).enumerate() {
            let row = format!(
                "{requests}{{admission=\"{admission}\",rate_limit=\"{limit}\",result=\"{result}\""
            );
            let Some(by_amount) = counts.by_amount(place) else {
                let _ = writeln!(self.limit_requests, "{row}}} {count}");
                continue;
            };
            for (amount, count) in by_amount {
                let amount = amount.as_str();
                let _ = writeln!(self.limit_requests, "{row},amount=\"{amount}\"}} {count}");
            }
        }
        let counters = counts.counters;
        let _ = writeln!(
            self.limit_counters,
            "{held}{{admission=\"{admission}\",rate_limit=\"{limit}\"}} {counters}"
        );
        let tokens = LIMIT_TOKENS.name;
        for (kind, count) in KINDS.into_iter().zip(counts.told.into_iter().flatten()) {
            let _ = writeln!(
                self.limit_tokens,
                "{tokens}{{admission=\"{admission}\",rate_limit=\"{limit}\",kind=\"{kind}\"}} {count}"
            );
        }
    }

    /// The page: each family that has a row, under its two head lines.
    fn write(self, out: &mut String) {
        for (family, rows) in [
            (REQUESTS, self.requests),
            (TICKETS, self.tickets),
            (HELD, self.held),
            (WAIT, self.wait),
            (LOAD_LIMIT_USE, self.load_limit_use),
            (LOAD_LIMIT_WORKERS, self.load_limit_workers),
            (LOAD_LIMIT_WITHOUT_WINDOW, self.load_limit_without_window),
            (LIMIT_REQUESTS, self.limit_requests),
            (LIMIT_COUNTERS, self.limit_counters),
            (LIMIT_TOKENS, self.limit_tokens),
            (PREEMPTED, self.preempted),
        ] {
            if rows.is_empty() {
                continue;
            }
            let Family { name, kind, help } = family;
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
            out.push_str(&rows);
        }
    }
}

/// A band as its label reads: one of the contract's four by its number,
/// and every other band as `other`.
fn band_label(band: Option<i32>) -> Cow<'static, str> {
    band.map_or(Cow::Borrowed("other"), |band| band.to_string().into())
}

/// `value` as a label's value: the text form escapes a backslash, a quote
/// and a line feed.
fn escaped(value: &str) -> Cow<'_, str> {
    if !value.contains(['\\', '"', '\n']) {
        return Cow::Borrowed(value);
    }
    let mut text = String::with_capacity(value.len() + 2);
    for letter in value.chars() {
        match letter {
            '\\' => text.push_str("\\\\"),
            '"' => text.push_str("\\\""),
            '\n' => text.push_str("\\n"),
            other => text.push(other),
        }
    }
    Cow::Owned(text)
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/series/tests.rs"]
mod tests;
