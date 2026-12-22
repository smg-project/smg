use crate::{engine::view::LoadRow, tracking::rank_credit::DispatchCounts};

#[derive(Clone, Copy, Debug)]
pub(crate) enum CostTerm {
    Load(LoadField),
    InFlight,
    /// The sends to the row that no report of it shows yet.
    SentRequests,
    /// Prompt tokens of those sends: each one's stated count, else its text's bytes over four.
    SentTokens,
}

impl CostTerm {
    pub(crate) const NAMES: [(&str, Self); 10] = [
        ("candidate.in_flight", Self::InFlight),
        ("load.active_kv_permille", Self::Load(LoadField::ActiveKv)),
        ("load.kv_usage_permille", Self::Load(LoadField::KvUsage)),
        ("load.queued", Self::Load(LoadField::Queued)),
        (
            "load.resident_tokens",
            Self::Load(LoadField::ResidentTokens),
        ),
        ("load.running", Self::Load(LoadField::Running)),
        (
            "load.running_prefill_tokens",
            Self::Load(LoadField::RunningPrefillTokens),
        ),
        (
            "load.waiting_uncached_tokens",
            Self::Load(LoadField::WaitingUncachedTokens),
        ),
        ("sent.requests", Self::SentRequests),
        ("sent.tokens", Self::SentTokens),
    ];

    pub(crate) fn named(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .find_map(|&(written, term)| (written == name).then_some(term))
    }

    pub(crate) fn reads_load(self) -> bool {
        matches!(self, Self::Load(_))
    }

    pub(crate) fn reads_sent(self) -> bool {
        matches!(self, Self::SentRequests | Self::SentTokens)
    }
}

pub(crate) const SIGNAL_FAMILY: &str = "signal.";

pub(crate) fn signal_named(written: &str) -> Option<&str> {
    written.strip_prefix(SIGNAL_FAMILY)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LoadField {
    Running,
    RunningPrefillTokens,
    Queued,
    WaitingUncachedTokens,
    KvUsage,
    ActiveKv,
    ResidentTokens,
}

#[derive(Debug, Default)]
pub(crate) struct Coefficients {
    pub(crate) in_flight: f64,
    active_kv: f64,
    kv_usage: f64,
    queued: f64,
    pub(crate) resident_tokens: f64,
    running: f64,
    pub(crate) running_prefill_tokens: f64,
    pub(crate) waiting_uncached_tokens: f64,
    pub(crate) sent_requests: f64,
    pub(crate) sent_tokens: f64,
}

impl Coefficients {
    pub(crate) fn of(terms: &[(CostTerm, f64)]) -> Self {
        let mut coefficients = Self::default();
        for &(term, coefficient) in terms {
            let field = match term {
                CostTerm::InFlight => &mut coefficients.in_flight,
                CostTerm::Load(field) => match field {
                    LoadField::ActiveKv => &mut coefficients.active_kv,
                    LoadField::KvUsage => &mut coefficients.kv_usage,
                    LoadField::Queued => &mut coefficients.queued,
                    LoadField::ResidentTokens => &mut coefficients.resident_tokens,
                    LoadField::Running => &mut coefficients.running,
                    LoadField::RunningPrefillTokens => &mut coefficients.running_prefill_tokens,
                    LoadField::WaitingUncachedTokens => &mut coefficients.waiting_uncached_tokens,
                },
                CostTerm::SentRequests => &mut coefficients.sent_requests,
                CostTerm::SentTokens => &mut coefficients.sent_tokens,
            };
            debug_assert!(
                coefficient != 0.0,
                "a named term has a coefficient other than zero"
            );
            *field = coefficient;
        }
        coefficients
    }

    pub(crate) fn names_optional_tokens(&self) -> bool {
        self.resident_tokens != 0.0 || self.running_prefill_tokens != 0.0
    }

    pub(crate) fn names_kv_or_running(&self) -> bool {
        self.active_kv != 0.0 || self.kv_usage != 0.0 || self.running != 0.0
    }

    /// A host may leave a text-only send's size unstated where no stage asks for a request's size,
    /// so a stage that holds a `sent.tokens` term asks for it.
    pub(crate) fn sizes_sends(&self) -> bool {
        self.sent_tokens != 0.0
    }

    /// A pass reads the count first, so it holds no sum across that read.
    #[inline(always)]
    pub(crate) fn add_sent(&self, sum: &mut f64, sent: DispatchCounts) {
        *sum += f64::from(sent.requests) * self.sent_requests;
        *sum += sent.tokens as f64 * self.sent_tokens;
    }

    /// A missing named value ends the sum under `over_least` and adds nothing otherwise.
    #[inline(always)]
    pub(crate) fn add_report<
        const OPTIONAL: bool,
        const WAITING: bool,
        const KV_OR_RUNNING: bool,
    >(
        &self,
        mut sum: f64,
        row: &LoadRow,
        over_least: bool,
    ) -> Option<f64> {
        if KV_OR_RUNNING {
            sum += f64::from(row.active_kv_permille) * self.active_kv;
            sum += f64::from(row.kv_usage_permille) * self.kv_usage;
        }
        sum += f64::from(row.queued) * self.queued;
        if OPTIONAL && self.resident_tokens != 0.0 {
            if row.resident_counted {
                sum += f64::from(row.resident_tokens) * self.resident_tokens;
            } else if over_least {
                return None;
            }
        }
        if KV_OR_RUNNING {
            sum += f64::from(row.running) * self.running;
        }
        if OPTIONAL && self.running_prefill_tokens != 0.0 {
            if row.running_prefill_reported {
                sum += f64::from(row.running_prefill_tokens) * self.running_prefill_tokens;
            } else if over_least {
                return None;
            }
        }
        if WAITING {
            // A queue reported by depth alone gives no count of its tokens.
            if row.waiting_uncached_tokens != 0 || row.queued == 0 {
                sum += f64::from(row.waiting_uncached_tokens) * self.waiting_uncached_tokens;
            } else if over_least {
                return None;
            }
        }
        Some(sum)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn report_sum(&self, row: &LoadRow) -> Option<f64> {
        let lacks_resident = self.resident_tokens != 0.0 && !row.resident_counted;
        let lacks_running_prefill =
            self.running_prefill_tokens != 0.0 && !row.running_prefill_reported;
        let lacks_waiting = self.waiting_uncached_tokens != 0.0
            && row.waiting_uncached_tokens == 0
            && row.queued != 0;
        if lacks_resident || lacks_running_prefill || lacks_waiting {
            return None;
        }
        self.add_report::<true, true, true>(0.0, row, false)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/stages/cost_terms/tests.rs"]
mod tests;
