//! Counts and statuses: the numbers a cell bounds.

use std::{collections::BTreeMap, fmt};

use serde::Deserialize;

/// A count: one number, or a range of `min` and `max`. A range read from a
/// cell file has a side at least: one with none would hold of every count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(try_from = "BoundFile")]
pub struct Bound {
    pub min: Option<u64>,
    pub max: Option<u64>,
}

impl Bound {
    /// Exactly `count`.
    pub fn exactly(count: u64) -> Self {
        Self {
            min: Some(count),
            max: Some(count),
        }
    }

    /// Whether `count` is inside the bound.
    pub fn holds(&self, count: u64) -> bool {
        self.min.is_none_or(|min| count >= min) && self.max.is_none_or(|max| count <= max)
    }

    /// Whether the bound holds of every count: none is under its least, and
    /// it has no greatest. As a count of answers it expects nothing. Among
    /// the statuses of a send it still says that the status may be carried,
    /// and in a step that waits for a report, that a report was read.
    pub(super) fn holds_of_all(&self) -> bool {
        self.min.unwrap_or(0) == 0 && self.max.is_none()
    }
}

impl fmt::Display for Bound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.min, self.max) {
            (Some(min), Some(max)) if min == max => write!(f, "{min}"),
            (Some(min), Some(max)) => write!(f, "{min} to {max}"),
            (Some(min), None) => write!(f, "{min} or more"),
            (None, Some(max)) => write!(f, "{max} or fewer"),
            (None, None) => write!(f, "any number"),
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged, expecting = "a count, or a map of `min` and `max`")]
enum BoundFile {
    Exactly(u64),
    Between(MinMax),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MinMax {
    min: Option<u64>,
    max: Option<u64>,
}

impl TryFrom<BoundFile> for Bound {
    type Error = String;

    fn try_from(file: BoundFile) -> Result<Self, String> {
        match file {
            BoundFile::Exactly(count) => Ok(Self::exactly(count)),
            BoundFile::Between(MinMax {
                min: None,
                max: None,
            }) => Err("a count with neither `min` nor `max` holds of every number".to_string()),
            BoundFile::Between(MinMax { min, max }) => Ok(Self { min, max }),
        }
    }
}

/// The statuses of a send's answers.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "one status for every answer, or a map of a status to a count"
)]
pub enum Statuses {
    /// Every answer carries this status.
    Every(u16),
    /// How many answers carry each status. A status the map leaves out is
    /// carried by none.
    Counted(BTreeMap<u16, Bound>),
}
