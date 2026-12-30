#![cfg_attr(
    not(feature = "in-process"),
    expect(dead_code, reason = "Only the engine over worker lists asks a shadow.")
)]

use std::{sync::atomic::AtomicU64, time::Duration};

use super::super::{
    decision::{PairSide, ShadowKind},
    view::{RequestFacts, WorkerId},
};

/// Binding rows of shadow counts per generation; the last row holds every binding from there on.
pub const SHADOW_ROWS: usize = 16;

#[derive(Debug, Default)]
#[repr(align(128))]
pub(crate) struct ShadowCounts([[[AtomicU64; ShadowKind::COUNT]; SHADOW_ROWS]; ShadowSide::COUNT]);

impl ShadowCounts {
    pub(crate) fn of(&self, binding: u32, side: ShadowSide, kind: ShadowKind) -> &AtomicU64 {
        let row = (binding as usize).min(SHADOW_ROWS - 1);
        &self.0[side.index()][row][kind.index()]
    }
}

/// Keep `smg_policy_compare_decisions_total` help and labels in sync with the gateway's
/// separate text and the engine's `ShadowSide::as_str` and `ShadowKind::as_str`.
#[cfg(feature = "controller")]
pub(crate) const POLICY_SHADOW_DECISIONS_HELP: &str = "Compare profiles' decisions beside the \
    live ones, by the binding's place in the policy document from 0 (15 stands for every binding \
    from the sixteenth on), by the side the profile is asked beside (single, prefill, decode, \
    decode-again) and by kind (agreed, other-target, other-outcome, skipped); a decision that \
    panicked is not counted";

/// For monotonic series, keep one initially empty record per engine for its lifetime.
/// Hold the scrape lock across updates (`Loaded::shadow_growth`).
#[derive(Debug, Default)]
pub(crate) struct ShadowsRead {
    document: u64,
    counts: [[[u64; ShadowKind::COUNT]; SHADOW_ROWS]; ShadowSide::COUNT],
}

impl ShadowsRead {
    /// Select the document before counting growth. A new document starts at zero, so its
    /// first counts are all growth.
    pub(crate) fn under(&mut self, document: u64) {
        if self.document != document {
            self.document = document;
            self.counts = Default::default();
        }
    }

    pub(crate) fn grew(&mut self, count: ShadowCount) -> u64 {
        let row = (count.binding as usize).min(SHADOW_ROWS - 1);
        let last = &mut self.counts[count.side.index()][row][count.kind.index()];
        let grew = count.count.saturating_sub(*last);
        *last = count.count;
        grew
    }
}

/// The side of the live decision a shadow decides, which picks its count table and metric label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ShadowSide {
    Single,
    Prefill,
    Decode,
    DecodeAgain,
}

impl ShadowSide {
    pub(crate) const COUNT: usize = 4;

    pub(crate) const ALL: [Self; Self::COUNT] =
        [Self::Single, Self::Prefill, Self::Decode, Self::DecodeAgain];

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Single => 0,
            Self::Prefill => 1,
            Self::Decode => 2,
            Self::DecodeAgain => 3,
        }
    }

    pub(crate) const fn of_pair(side: PairSide) -> Self {
        match side {
            PairSide::Prefill => Self::Prefill,
            PairSide::Decode => Self::Decode,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::DecodeAgain => "decode-again",
        }
    }
}

/// One shadow count as reported by `InProcess::shadow_counts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ShadowCount {
    /// Capped at [`SHADOW_ROWS`] minus one: the last row combines all bindings from there.
    pub binding: u32,
    pub side: ShadowSide,
    pub kind: ShadowKind,
    pub count: u64,
}

/// With less budget left, a shadow could make the controller refuse a late answer at its final
/// check.
pub(crate) const SHADOW_FLOOR: Duration = Duration::from_millis(1);

pub(crate) fn budget_left(facts: &RequestFacts<'_>) -> Duration {
    match facts.budget_micros {
        0 => Duration::MAX,
        micros => Duration::from_micros(micros.into()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shadowed {
    pub(crate) binding: u32,
    pub(crate) kind: ShadowKind,
    pub(crate) first: Option<WorkerId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shadow {
    NotDue,
    Said(Shadowed),
    Faulted,
}
