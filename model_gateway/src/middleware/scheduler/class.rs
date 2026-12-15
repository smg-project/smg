/// Requested priority. See [`Class::parse_header`] for fallback rules.
pub const PRIORITY_HEADER: &str = "x-smg-priority";

/// Derived `Ord` makes `min` enforce tenant caps. Discriminants index the packed slot counts
/// in ascending priority order. YAML uses lowercase class names.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum Class {
    /// Background or batch jobs. Higher classes with `can_preempt` may preempt before TTFT.
    Bulk = 0,
    /// The requested class without a header, still subject to the tenant cap.
    Default = 1,
    /// Latency-sensitive traffic (chat completions, autocomplete).
    Interactive = 2,
    /// Internal control-plane traffic. Highest priority, immune to scheduler preemption.
    /// Tenant caps normally keep external clients below this class.
    System = 3,
}

impl Class {
    pub const ALL: [Class; 4] = [Self::Bulk, Self::Default, Self::Interactive, Self::System];

    /// Trim whitespace and ignore ASCII case without allocating. Unknown or empty values fall
    /// back to [`Class::Default`] so a header typo cannot fail admission.
    pub fn parse_header(value: &str) -> Class {
        Self::lookup(value).unwrap_or(Self::Default)
    }

    /// Match `--priority-scheduler-default-max-class` as in [`Self::parse_header`], but reject
    /// unknown names with the valid choices so flag typos surface at startup.
    pub fn parse_name(value: &str) -> Result<Class, UnknownClassName> {
        Self::lookup(value).ok_or_else(|| UnknownClassName(value.trim().to_owned()))
    }

    fn lookup(value: &str) -> Option<Class> {
        let trimmed = value.trim();
        Self::ALL
            .into_iter()
            .find(|class| trimmed.eq_ignore_ascii_case(class.as_str()))
    }

    /// The gateway uses this value for tenant caps in specs built from flags. It must match
    /// the implicit priority table, with `Default` at zero and 100 points per class step.
    pub const fn band(self) -> i32 {
        100 * (self as i32 - Self::Default as i32)
    }

    /// Lowercase name for metrics and structured logs. Do not use it for wire serialization.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bulk => "bulk",
            Self::Default => "default",
            Self::Interactive => "interactive",
            Self::System => "system",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("unknown priority class `{0}`; expected one of system, interactive, default, bulk")]
pub struct UnknownClassName(pub String);

#[cfg(test)]
#[path = "../../../tests/unit/middleware/scheduler/class/tests.rs"]
mod tests;
