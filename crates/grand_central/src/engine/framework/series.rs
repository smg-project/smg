//! Prometheus text for scrapes, off the request path. See
//! [`InProcess::render_series`](crate::engine::InProcess::render_series) for families and labels.
//! Build the page on each scrape so names removed from the spec disappear.
//! A host recorder would retain their series.
//!
//! Each family has one writer per page. The controller's recorder owns the two spec
//! families for its source, so its page appends only the other families here.
//! Scrape labels distinguish the engine's own spec generation from the controller's.
//!
//! Host and spec metrics apply under every spec. Omit admission and tenant families
//! when the spec requests none. Sheds appear from the engine's first shed onwards.
//! The engine over worker lists keeps shed, tenant cut and spec apply counts
//! for its lifetime across spec changes.

use std::{borrow::Cow, fmt::Write as _, sync::Arc};

use super::{
    admission::{
        self, AdmissionCount, AdmissionResult, PutOutCount, TicketCounts, WAIT_BOUNDS_MICROS,
    },
    limits::{Counts, KINDS, RESULTS},
    Engine,
};
use crate::engine::decision::ShedReason;

const REQUESTS: Family = Family {
    name: "smg_policy_admission_requests_total",
    kind: "counter",
    help: "Requests of a held band by their first answer.",
};
const TICKETS: Family = Family {
    name: "smg_policy_admission_tickets_total",
    kind: "counter",
    help: "Tickets by their end.",
};
/// Under `can_preempt`, `band` belongs to the placed request and `by_band` to the arrival.
/// Preemption can occur before or after the first byte.
const PREEMPTED: Family = Family {
    name: "smg_policy_admission_preempted_total",
    kind: "counter",
    help: "Placed requests that an arrival put out.",
};
/// Waiting tickets leave the capped count at their turn, even before take-up.
const HELD: Family = Family {
    name: "smg_policy_admission_held",
    kind: "gauge",
    help: "The tickets held now.",
};
/// One observation in seconds per ticket, recorded at its end.
const WAIT: Family = Family {
    name: "smg_policy_admission_wait_seconds",
    kind: "histogram",
    help: "How long a ticket waited.",
};
/// `load_limit` indexes the role's list. No request is judged by the model pool's ratio.
const LOAD_LIMIT_USE: Family = Family {
    name: "smg_policy_admission_load_limit_use_ratio",
    kind: "gauge",
    help: "The summed load of the workers that a load limit counts, over their summed limits. Each worker is judged by itself, so a value under 1 does not say that every worker has capacity. An encoders' load limit with no list that holds a worker reads 0.",
};
const LOAD_LIMIT_WORKERS: Family = Family {
    name: "smg_policy_admission_load_limit_workers",
    kind: "gauge",
    help: "The workers a load limit counts. Zero says that no ready worker holds the report or the signal value it reads.",
};
/// Among workers the limit counts, include those missing a running window the limit reads.
const LOAD_LIMIT_WITHOUT_WINDOW: Family = Family {
    name: "smg_policy_admission_load_limit_workers_without_window",
    kind: "gauge",
    help: "The workers a load limit counts that state no running window. Each always has capacity, and the use ratio leaves it out.",
};
const LIMIT_REQUESTS: Family = Family {
    name: "smg_policy_admission_rate_limit_requests_total",
    kind: "counter",
    help: "Requests at their first decision, by a rate limit's answer.",
};
const LIMIT_COUNTERS: Family = Family {
    name: "smg_policy_admission_rate_limit_counters",
    kind: "gauge",
    help: "The counters a rate limit holds now.",
};
/// For limits that state a token kind, count tokens reported at good ends of charged requests.
const LIMIT_TOKENS: Family = Family {
    name: "smg_policy_admission_rate_limit_tokens_total",
    kind: "counter",
    help: "Tokens of a rate limit's charged requests at their ends, by kind.",
};
/// Count once at the first decision. Omit tenant labels because a spec may name 65,536 tenants.
const TENANT_CUTS: Family = Family {
    name: "smg_policy_tenant_priority_cut_total",
    kind: "counter",
    help: "Requests whose stated priority band was cut to their tenant's highest.",
};
const SPEC: Family = Family {
    name: "smg_policy_spec_generation",
    kind: "gauge",
    help: "The generation of the policy spec the engine runs.",
};
/// `applied` includes startup. On `rejected` the previous spec stays in force.
const SPEC_APPLIES: Family = Family {
    name: "smg_policy_spec_apply_total",
    kind: "counter",
    help: "Policy spec documents handed to the engine, by result (applied, rejected).",
};
/// The last stated host count is the divisor for `share: auto`. Zero means none stated.
const HOSTS: Family = Family {
    name: "smg_policy_hosts",
    kind: "gauge",
    help:
        "Hosts deciding alone under the policy spec, as last stated to the engine (0: none stated).",
};
/// Current spec's wait in seconds for a first host count under `share: auto`, measured by upkeep.
const HOSTS_WAIT: Family = Family {
    name: "smg_policy_hosts_wait_seconds",
    kind: "gauge",
    help: "How long the policy spec in force waited, or has waited so far, for a first count of hosts (0: it never waited).",
};
/// Counted once per live keyed decision or covered pair side turned away at lookup, placed or
/// shed; a decode call decides the decode side again and counts it again.
const SESSION_TABLE_FULL: Family = Family {
    name: "smg_policy_session_table_full_total",
    kind: "counter",
    help: "Keyed decisions a full session table turned away at lookup.",
};
/// Keep model, binding and tenant out of the labels.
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
/// The link's keepalive ends a session within ten seconds of its controller's silence.
#[cfg(feature = "follower")]
const WITHOUT_CONTROLLER: Family = Family {
    name: "smg_policy_without_controller_seconds",
    kind: "gauge",
    help:
        "How long a gateway under a controller has had no session with one (0: a session stands).",
};
/// A fleet that stands still is told nothing, so the age grows under a session too.
#[cfg(feature = "follower")]
const WORKER_LIST_AGE: Family = Family {
    name: "smg_policy_worker_list_age_seconds",
    kind: "gauge",
    help: "How long ago a gateway under a controller last wrote the worker list it follows: a whole list its controller told, or one change.",
};

/// The scrape's lowercase `reason` values differ from the names on the wire and in explanations.
const fn shed_reason(reason: ShedReason) -> &'static str {
    match reason {
        ShedReason::Saturated => "saturated",
        ShedReason::FlowLimit => "flow-limit",
        ShedReason::NoEndpoints => "no-endpoints",
        ShedReason::PolicyDeclined => "policy-declined",
        ShedReason::Deadline => "deadline",
    }
}

/// Keep labels in [`admission::TicketEnd`] order.
const ENDS: [&str; admission::ENDS] = ["turn", "waited", "closed", "client", "abandoned", "aged"];

/// Match [`WAIT_BOUNDS_MICROS`] one for one in seconds. `+Inf` follows the finite bounds.
const WAIT_BOUNDS: [&str; WAIT_BOUNDS_MICROS.len()] = [
    "0.01", "0.05", "0.1", "0.5", "1", "5", "10", "30", "60", "300", "900", "3600",
];

struct Family {
    name: &'static str,
    kind: &'static str,
    help: &'static str,
}

impl Engine {
    /// Leave `out` unchanged if the spec neither states nor reads a priority.
    pub(crate) fn render_tenant_cuts(&self, count: u64, out: &mut String) {
        let Family { name, kind, help } = TENANT_CUTS;
        if self.cuts_bands() {
            let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
            let _ = writeln!(out, "{name} {count}");
        }
    }

    /// The caller supplies only positive counts. An empty slice leaves `out` unchanged.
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

    /// Both in seconds. A host that wrote no list yet states no `list_age`: no row of it.
    #[cfg(feature = "follower")]
    pub(crate) fn render_followed(alone: f64, list_age: Option<f64>, out: &mut String) {
        let gauges = [
            (WITHOUT_CONTROLLER, Some(alone)),
            (WORKER_LIST_AGE, list_age),
        ];
        for (Family { name, kind, help }, seconds) in gauges {
            if let Some(seconds) = seconds {
                let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
                let _ = writeln!(out, "{name} {seconds}");
            }
        }
    }

    /// Append admission families to `out`, leaving it unchanged if the spec requests none.
    /// The host supplies waiting tickets per admission in `waiting`. Missing names mean zero.
    /// Read load limits and copy their names under the lock used to update them.
    /// Format their rows after releasing it so decisions never wait for the scrape's text.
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

/// Include both apply counts even when zero.
pub(crate) fn render_spec(generation: u64, applied: u64, rejected: u64, out: &mut String) {
    let Family { name, kind, help } = SPEC;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {generation}");
    let Family { name, kind, help } = SPEC_APPLIES;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name}{{result=\"applied\"}} {applied}");
    let _ = writeln!(out, "{name}{{result=\"rejected\"}} {rejected}");
}

pub(crate) fn render_hosts(hosts: u32, waited_micros: u64, out: &mut String) {
    let Family { name, kind, help } = HOSTS;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {hosts}");
    let Family { name, kind, help } = HOSTS_WAIT;
    let seconds = waited_micros as f64 / 1_000_000.0;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {seconds}");
}

pub(crate) fn render_session_table_full(turned_away: u64, out: &mut String) {
    let Family { name, kind, help } = SESSION_TABLE_FULL;
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} {kind}");
    let _ = writeln!(out, "{name} {turned_away}");
}

/// With no counted workers the ratio is 1, except for an encoder pool with no list
/// containing a worker. [`Engine::render_series`] writes 0 in that case and when
/// the limit counts at least one worker but none supplies the running window it reads.
fn ratio(used: f64, ceiling: f64) -> f64 {
    if ceiling > 0.0 {
        used / ceiling
    } else {
        1.0
    }
}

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

    /// Buckets include their upper bound. Each ticket end adds one wait to the histogram.
    /// `count-only` issues no tickets. It retains the admission name's ticket totals,
    /// zero if that name never held a request.
    /// Without ageing, emit `aged` only for bands with a positive `aged` count from a prior spec.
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

    /// `rate_limit` indexes the admission's list. Include zero counts for first decisions.
    /// For `refused` and `would-refuse`, [`Counts::by_amount`] groups by the first amount
    /// without room. Keep amounts the limit states or still counts for that result.
    /// Other results omit `amount`, which scrapes read as empty.
    /// Emit all three token rows if the limit states any token kind, else none ([`Counts::told`]).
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

/// Pass `Some` for the contract's four bands and `None` for all others (`other`).
fn band_label(band: Option<i32>) -> Cow<'static, str> {
    band.map_or(Cow::Borrowed("other"), |band| band.to_string().into())
}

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
