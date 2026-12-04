//! The engine's series as the text a scrape reads.
//!
//! An engine keeps what some of its steps count, and a host's scrape reads
//! it. This module writes that read in the Prometheus text form
//! ([`Engine::render_series`]), so a family is named once, here, for every
//! host that serves a scrape: a host appends the text to its page and
//! keeps no series of these families. The door of a gateway's own process
//! is [`InProcess::render_series`](crate::engine::InProcess::render_series),
//! whose doc lists the families.
//!
//! The text is written and not handed to a host's recorder for one reason:
//! a row is labelled by what a document names (an admission, a model, a
//! line's place), and a row whose name leaves the document must leave the
//! page. A recorder keeps a series it was handed once.
//!
//! No request reads this module. An engine whose document asks for none of
//! the families writes nothing.

use std::{borrow::Cow, fmt::Write as _};

use super::{
    admission::{AdmissionCount, AdmissionResult},
    limits::RESULTS,
    Engine,
};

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
/// The tickets an admission holds now.
const HELD: Family = Family {
    name: "smg_policy_admission_held",
    kind: "gauge",
    help: "The tickets held now.",
};
/// How long a ticket waited, in seconds.
const WAIT: Family = Family {
    name: "smg_policy_admission_wait_seconds",
    kind: "histogram",
    help: "How long a ticket waited.",
};
/// A line's use over its limit in one model's pool, by `admission`,
/// `model` and `line`.
const LINE_USE: Family = Family {
    name: "smg_policy_admission_line_use_ratio",
    kind: "gauge",
    help: "A line's use over its limit. At 1 the line is crossed.",
};
/// The workers a line counts in that pool.
const LINE_WORKERS: Family = Family {
    name: "smg_policy_admission_line_workers",
    kind: "gauge",
    help: "The workers a line counts. Zero says its reports are stale.",
};
/// Requests at their first decision by a limit's answer, by `admission`,
/// `limit` and `result`.
const LIMIT_REQUESTS: Family = Family {
    name: "smg_policy_admission_limit_requests_total",
    kind: "counter",
    help: "Requests at their first decision, by a limit's answer.",
};
/// The counters a limit holds now, by `admission` and `limit`.
const LIMIT_COUNTERS: Family = Family {
    name: "smg_policy_admission_limit_counters",
    kind: "gauge",
    help: "The counters a limit holds now.",
};

/// The ends of a ticket, as [`TICKETS`] labels them.
const ENDS: [&str; 5] = ["turn", "waited", "closed", "client", "abandoned"];

/// A family of the page: its name, its kind and its one line of help.
struct Family {
    name: &'static str,
    kind: &'static str,
    help: &'static str,
}

impl Engine {
    /// Appends the series this engine keeps to `out`, a scrape's page in
    /// the Prometheus text form: the one body of every host's page. The
    /// families and their labels are listed where a gateway's own process
    /// asks for them
    /// ([`InProcess::render_series`](crate::engine::InProcess::render_series)).
    ///
    /// An engine whose document asks for none of the families leaves
    /// `out` as it was. A line is read under the lock the lines are
    /// restated under, so its names are copied there and its text is
    /// written behind the lock: no decision waits on a page's text.
    pub(crate) fn render_series(&self, out: &mut String) {
        let Some(admitted) = self.admitted() else {
            return;
        };
        let mut text = Text::default();
        admitted.counts(|count| text.count(&count));
        let mut lines = Vec::new();
        admitted.uses(|line| {
            let names = (line.admission.to_owned(), line.model.to_owned());
            lines.push((names, line.line, ratio(line.used, line.limit), line.workers));
        });
        for ((admission, model), line, ratio, workers) in &lines {
            text.line((admission, model, *line), *ratio, *workers);
        }
        admitted.limit_counts(|admission, limit, counts, counters| {
            text.limit((admission, limit), counts, counters);
        });
        text.write(out);
    }
}

/// A line's use over its limit. A line that counts no worker has no limit
/// to stand under: it reads 1, the ratio a crossed line begins at.
fn ratio(used: f64, limit: f64) -> f64 {
    if limit > 0.0 {
        used / limit
    } else {
        1.0
    }
}

/// The rows of the admission's eight families as they are told, a family
/// a text.
#[derive(Default)]
struct Text {
    requests: String,
    tickets: String,
    held: String,
    wait: String,
    line_use: String,
    line_workers: String,
    limit_requests: String,
    limit_counters: String,
    /// The admissions whose own rows are written: a document's sixteen at
    /// most.
    told: Vec<String>,
}

impl Text {
    /// One count: its row of the requests, by the answer's name.
    ///
    /// Under `log-only` no ticket is issued, so the rows of the three
    /// ticket families read zero. A band's ticket rows are written with
    /// the band's count of `would-hold`, the answer of that mode alone,
    /// which is told once, and an admission's own rows with the first of
    /// them. An admission that holds requests has no row of those three
    /// families yet: the engine counts no ticket's end.
    fn count(&mut self, count: &AdmissionCount<'_>) {
        let admission = escaped(count.admission);
        let band = count
            .band
            .map_or(Cow::Borrowed("other"), |band| band.to_string().into());
        let result = match count.result {
            AdmissionResult::Passed => "passed",
            AdmissionResult::WouldHold => "would-hold",
            AdmissionResult::Held => "held",
            AdmissionResult::Full => "full",
            AdmissionResult::Closed => "closed",
        };
        let name = REQUESTS.name;
        let _ = writeln!(
            self.requests,
            "{name}{{admission=\"{admission}\",band=\"{band}\",result=\"{result}\"}} {}",
            count.count
        );
        if count.result != AdmissionResult::WouldHold {
            return;
        }
        let name = TICKETS.name;
        for end in ENDS {
            let _ = writeln!(
                self.tickets,
                "{name}{{admission=\"{admission}\",band=\"{band}\",end=\"{end}\"}} 0"
            );
        }
        if self.told.iter().any(|told| told == count.admission) {
            return;
        }
        self.told.push(count.admission.to_owned());
        let (held, wait) = (HELD.name, WAIT.name);
        let _ = writeln!(self.held, "{held}{{admission=\"{admission}\"}} 0");
        let _ = writeln!(
            self.wait,
            "{wait}_bucket{{admission=\"{admission}\",le=\"+Inf\"}} 0\n{wait}_sum{{admission=\"{admission}\"}} 0\n{wait}_count{{admission=\"{admission}\"}} 0"
        );
    }

    /// One line as it stands, by its admission, its model and its place:
    /// its use over its limit, and the workers it counts.
    fn line(&mut self, (admission, model, line): (&str, &str, usize), ratio: f64, workers: u32) {
        let labels = format!(
            "{{admission=\"{}\",model=\"{}\",line=\"{line}\"}}",
            escaped(admission),
            escaped(model)
        );
        let (line_use, line_workers) = (LINE_USE.name, LINE_WORKERS.name);
        let _ = writeln!(self.line_use, "{line_use}{labels} {ratio}");
        let _ = writeln!(self.line_workers, "{line_workers}{labels} {workers}");
    }

    /// One limit as it stands, by its admission and its place in that
    /// one's list: a row of the requests for each result a limit counts,
    /// a count of zero too, and the counters it holds.
    fn limit(
        &mut self,
        (admission, limit): (&str, usize),
        counts: [u64; RESULTS.len()],
        counters: usize,
    ) {
        let admission = escaped(admission);
        let (requests, held) = (LIMIT_REQUESTS.name, LIMIT_COUNTERS.name);
        for (result, count) in RESULTS.into_iter().zip(counts) {
            let _ = writeln!(
                self.limit_requests,
                "{requests}{{admission=\"{admission}\",limit=\"{limit}\",result=\"{result}\"}} {count}"
            );
        }
        let _ = writeln!(
            self.limit_counters,
            "{held}{{admission=\"{admission}\",limit=\"{limit}\"}} {counters}"
        );
    }

    /// The page: each family that has a row, under its two head lines.
    fn write(self, out: &mut String) {
        for (family, rows) in [
            (REQUESTS, self.requests),
            (TICKETS, self.tickets),
            (HELD, self.held),
            (WAIT, self.wait),
            (LINE_USE, self.line_use),
            (LINE_WORKERS, self.line_workers),
            (LIMIT_REQUESTS, self.limit_requests),
            (LIMIT_COUNTERS, self.limit_counters),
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
