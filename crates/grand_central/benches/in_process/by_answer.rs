//! `--entry place_by`: the one call ([`super::place`]) asked as the `place`
//! entry asks it, through the placing call of a host that may hold a
//! controller's answer for a request ([`InProcess::place_by`]), with none
//! held. What that call costs a host that holds no answer is this entry's
//! count less the `place` entry's.
//!
//! [`InProcess::place_by`]: smg_grand_central::engine::InProcess::place_by

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use smg_grand_central::{
    engine::{Asked, InProcess, PlaceRequest, Unplaced},
    tracking::Placement,
};
use smg_worker::{identity::basic::Worker, registry::Generation};

use super::Run;

/// The word of `--entry` that asks the one call by the answer its host
/// holds, with none held.
pub(super) const ENTRY: &str = "place_by";

/// A host's value of a generation of workers: the answer's type is named
/// over it. The run holds no answer, and makes no such value.
#[derive(Debug)]
struct Lists(Arc<[Arc<dyn Worker>]>);

impl Generation for Lists {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        Self(members)
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.0
    }
}

/// Whether this run's requests are placed by the answer their host holds:
/// what the result line's word says.
static STATED: AtomicBool = AtomicBool::new(false);

/// Whether `run` asks the one call by the answer its host holds.
pub(super) fn stated(run: &Run) -> bool {
    let stated = run.entry == ENTRY;
    STATED.store(stated, Ordering::Relaxed);
    stated
}

/// `request` placed by the call of a host that may hold an answer for it,
/// with none held. A `None` written by hand names the answer's type.
#[inline]
pub(super) fn placed<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    engine.place_by(request, None::<Asked<'_, Lists>>).0
}

/// The result line's word for a run placed by the answer its host holds.
pub(super) fn word() -> Option<&'static str> {
    STATED.load(Ordering::Relaxed).then_some(" entry=place_by")
}
