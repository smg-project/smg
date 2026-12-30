use std::{collections::BTreeMap, fmt};

use serde::Deserialize;

/// A range read from a cell file has a side at least: one with none would hold of every count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(try_from = "BoundFile")]
pub struct Bound {
    pub min: Option<u64>,
    pub max: Option<u64>,
}

impl Bound {
    pub fn exactly(count: u64) -> Self {
        Self {
            min: Some(count),
            max: Some(count),
        }
    }

    pub fn holds(&self, count: u64) -> bool {
        self.min.is_none_or(|min| count >= min) && self.max.is_none_or(|max| count <= max)
    }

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

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(
    untagged,
    expecting = "one status for every answer, or a map of a status to a count"
)]
pub enum Statuses {
    Every(u16),
    Counted(BTreeMap<u16, Bound>),
}
