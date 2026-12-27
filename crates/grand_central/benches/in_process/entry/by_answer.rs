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

pub(super) const ENTRY: &str = "place_by";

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

static STATED: AtomicBool = AtomicBool::new(false);

pub(super) fn stated(run: &Run) -> bool {
    let stated = run.entry == ENTRY;
    STATED.store(stated, Ordering::Relaxed);
    stated
}

#[inline]
pub(super) fn placed<'a>(
    engine: &'static InProcess,
    request: &PlaceRequest<'a>,
) -> Result<Placement<'a>, Unplaced> {
    engine.place_by(request, None::<Asked<'_, Lists>>).0
}

pub(super) fn word() -> Option<&'static str> {
    STATED.load(Ordering::Relaxed).then_some(" entry=place_by")
}
