#[cfg(feature = "in-process")]
use std::collections::HashMap;
use std::{cmp::Ordering, collections::BTreeMap};

use rustc_hash::FxHashMap;

use super::{selector, ViewSpec};

/// The lists a generation declares, as a worker's [`Candidate`](crate::engine::view::Candidate) row
/// reads them: engine family and zone by position from 1, and one bit per label selector it meets.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ViewLists {
    /// The label selectors in key order, each with its bit: a worker's labels are in key order
    /// too, so one pass over both finds every selector the worker meets.
    labels: Vec<LabelSelector>,
    zones: FxHashMap<Box<str>, u16>,
    engines: FxHashMap<Box<str>, u16>,
}

#[derive(Debug, PartialEq, Eq)]
struct LabelSelector {
    key: Box<str>,
    value: Option<Box<str>>,
    bit: u8,
}

/// What one worker's registration reads as under a generation's lists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ViewListPositions {
    /// Position from 1; `0` when the list does not name it.
    pub engine_kind: u16,
    /// Position from 1; `0` for a worker with no zone and for a zone the list does not name.
    pub zone: u16,
    pub labels: u64,
}

impl ViewLists {
    pub(in crate::document) fn of(view: &ViewSpec) -> Self {
        let positions = |list: &[String]| {
            let named = list.iter().zip(1u16..);
            named.map(|(name, at)| (name.as_str().into(), at)).collect()
        };
        let sides = |(label, bit): (&String, u8)| {
            let (key, value) = selector(label);
            LabelSelector {
                key: key.into(),
                value: value.map(Into::into),
                bit,
            }
        };
        let mut labels: Vec<LabelSelector> = view.labels.iter().zip(0u8..).map(sides).collect();
        // The sort is stable: selectors of one key keep the list's order.
        labels.sort_by(|a, b| a.key.cmp(&b.key));
        Self {
            labels,
            zones: positions(&view.zones),
            engines: positions(&view.engines),
        }
    }

    /// Whether the generation declares no list, so every worker's [`ViewListPositions`] read 0
    /// and a store looks nothing up.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.labels.is_empty() && self.zones.is_empty() && self.engines.is_empty()
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's scrape counts the rows outside the lists"
        )
    )]
    #[must_use]
    pub(crate) fn names_a_family_or_zone(&self) -> bool {
        !self.zones.is_empty() || self.names_a_family()
    }

    /// Whether these lists name an engine family. A list of families with no entry leaves no
    /// worker outside it, whatever the worker names: a caller that reads a worker's family at a
    /// cost asks first.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's scrape counts the rows outside the lists"
        )
    )]
    #[must_use]
    pub(crate) fn names_a_family(&self) -> bool {
        !self.engines.is_empty()
    }

    /// A worker's [`ViewListPositions`] under these lists, from the engine family, zone and
    /// labels of its registration.
    #[must_use]
    pub fn positions(
        &self,
        engine: &str,
        zone: Option<&str>,
        labels: &BTreeMap<String, String>,
    ) -> ViewListPositions {
        ViewListPositions {
            engine_kind: self.engine(engine).0.unwrap_or(0),
            zone: self.zone(zone).0.unwrap_or(0),
            labels: self.met(labels),
        }
    }

    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(
            dead_code,
            reason = "a controller's scrape counts the rows outside the lists"
        )
    )]
    #[must_use]
    pub(crate) fn outside(&self, engine: &str, zone: Option<&str>) -> (bool, bool) {
        (self.engine(engine).1, self.zone(zone).1)
    }

    fn engine(&self, engine: &str) -> (Option<u16>, bool) {
        let at = self.engines.get(engine).copied();
        let outside = at.is_none() && !engine.is_empty() && !self.engines.is_empty();
        (at, outside)
    }

    fn zone(&self, zone: Option<&str>) -> (Option<u16>, bool) {
        let zone = zone.filter(|zone| !zone.is_empty());
        let at = zone.and_then(|zone| self.zones.get(zone).copied());
        let outside = at.is_none() && zone.is_some() && !self.zones.is_empty();
        (at, outside)
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn matches_mask(&self, labels: &HashMap<String, String>, mask: u64) -> bool {
        if mask == 0 {
            return true;
        }
        let mut met = 0u64;
        for want in &self.labels {
            let bit = 1u64 << want.bit;
            if mask & bit == 0 {
                continue;
            }
            if labels
                .get(want.key.as_ref())
                .is_some_and(|held| want.value.as_deref().is_none_or(|v| v == held.as_str()))
            {
                met |= bit;
            }
        }
        met == mask
    }

    fn met(&self, labels: &BTreeMap<String, String>) -> u64 {
        let mut bits = 0;
        let mut wanted = self.labels.iter().peekable();
        'held: for (key, held) in labels {
            while let Some(want) = wanted.peek() {
                match (*want.key).cmp(key.as_str()) {
                    Ordering::Less => {}
                    Ordering::Greater => continue 'held,
                    Ordering::Equal => {
                        let value = want.value.as_deref();
                        let met = value.is_none_or(|value| value == held.as_str());
                        bits |= u64::from(met) << want.bit;
                    }
                }
                wanted.next();
            }
            break;
        }
        bits
    }
}
