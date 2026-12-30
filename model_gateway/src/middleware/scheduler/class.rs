pub const PRIORITY_HEADER: &str = "x-smg-priority";

/// Derived `Ord` makes `min` enforce tenant caps. Discriminants index the packed slot counts
/// in ascending priority order. YAML uses lowercase class names.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum Class {
    Bulk = 0,
    Default = 1,
    Interactive = 2,
    System = 3,
}

impl Class {
    pub const ALL: [Class; 4] = [Self::Bulk, Self::Default, Self::Interactive, Self::System];

    /// Parses a priority header value, trimmed and ignoring ASCII case; an unknown value gives
    /// `Default`.
    pub fn parse_header(value: &str) -> Class {
        Self::lookup(value).unwrap_or(Self::Default)
    }

    /// Parses a class name as [`Self::parse_header`] does, but errors on an unknown name, such as a
    /// typo in `--priority-scheduler-default-max-class`.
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
