//! Each published world keeps the spec its decisions run under.

#[cfg(feature = "in-process")]
use std::sync::Arc;
use std::{ops::Deref, time::Instant};

#[cfg(feature = "in-process")]
use smg_worker::load::state::LoadSnapshot;
#[cfg(feature = "controller")]
use tokio::sync::watch;
#[cfg(feature = "in-process")]
use tokio::sync::Notify;

#[cfg(feature = "controller")]
use crate::engine::in_process::{HeldFaults, CATCHUP_PASSES};
#[cfg(feature = "in-process")]
use crate::engine::in_process::{InProcess, Loaded, SpecHandle};
#[cfg(feature = "controller")]
use crate::engine::{
    in_process::{GenNotify, RevisionChange},
    view::WorkerId,
    CacheIndexes,
};
#[cfg(any(not(feature = "in-process"), feature = "controller"))]
use crate::stages::Lifecycle;
use crate::{document::spec::AppliedSpec, store::StaleGeneration, tracking::lease::Membership};

/// All three counts are zero without `in-process`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EngineFaults {
    pub decisions: u64,
    pub events: u64,
    pub upkeep: u64,
}

fn engine_faults([decisions, events, upkeep]: [u64; 3]) -> EngineFaults {
    EngineFaults {
        decisions,
        events,
        upkeep,
    }
}

/// Decisions hold the spec only through their world, so only a thread applying a spec or publishing
/// a world frees retired stages.
#[derive(Debug)]
pub(crate) struct Applied {
    #[cfg(feature = "in-process")]
    engine: Arc<InProcess>,
    #[cfg(feature = "in-process")]
    spec: SpecHandle,
    #[cfg(not(feature = "in-process"))]
    spec: AppliedSpec,
    #[cfg(feature = "controller")]
    origin: Instant,
    #[cfg(feature = "controller")]
    copies_faults: Arc<HeldFaults>,
    #[cfg(feature = "controller")]
    copies: Option<Arc<Self>>,
}

impl Applied {
    /// The store starts with [`AppliedSpec::unbound`]. Pass the store clock's origin.
    pub(crate) fn unbound(origin: Instant) -> Self {
        let spec = AppliedSpec::unbound();
        #[cfg(feature = "in-process")]
        let applied = {
            let engine = Arc::new(InProcess::with_origin(spec, origin));
            let spec = engine.spec();
            Self {
                engine,
                spec,
                #[cfg(feature = "controller")]
                origin,
                #[cfg(feature = "controller")]
                copies_faults: Arc::default(),
                #[cfg(feature = "controller")]
                copies: None,
            }
        };
        #[cfg(not(feature = "in-process"))]
        let applied = {
            let _ = origin;
            Self { spec }
        };
        applied
    }

    #[cfg(feature = "controller")]
    fn unbound_with_faults(origin: Instant, copies_faults: Arc<HeldFaults>) -> Self {
        let spec = AppliedSpec::unbound();
        let engine = Arc::new(InProcess::with_origin_and_faults(
            spec,
            origin,
            Arc::clone(&copies_faults),
        ));
        let spec = engine.spec();
        Self {
            engine,
            spec,
            origin,
            copies_faults,
            copies: None,
        }
    }

    /// Take the workers lock then the loads lock and, with both held, call this after the last
    /// check that can refuse the generation; publish the spec on success.
    pub(crate) fn next(
        &self,
        #[cfg_attr(not(feature = "controller"), expect(unused_mut))] mut spec: AppliedSpec,
        #[cfg(feature = "controller")] copy_indexes: Option<&Arc<dyn CacheIndexes>>,
    ) -> Result<Self, StaleGeneration> {
        #[cfg(feature = "in-process")]
        let next = {
            #[cfg(feature = "controller")]
            let copies_spec = spec.take_copies();
            #[cfg(feature = "controller")]
            let clear_loads = self.spec.engine().keeps_loads() || spec.engine().keeps_loads();
            self.engine.apply(spec)?;
            #[cfg(feature = "controller")]
            if clear_loads {
                self.engine.clear_kept_loads();
            }
            #[cfg(feature = "controller")]
            let copies = match (self.copies.as_ref(), copies_spec) {
                (Some(standing), Some(cs)) => Some(Arc::new(standing.next(cs, None)?)),
                (None, Some(cs)) => {
                    let next =
                        Self::unbound_with_faults(self.origin, Arc::clone(&self.copies_faults))
                            .next(cs, None)?;
                    if let Some(indexes) = copy_indexes {
                        next.front().affinity().set_indexes(Arc::clone(indexes));
                    }
                    Some(Arc::new(next))
                }
                (Some(standing), None) => {
                    standing.engine.retire();
                    None
                }
                (None, None) => None,
            };
            Self {
                engine: Arc::clone(&self.engine),
                spec: self.engine.spec(),
                #[cfg(feature = "controller")]
                origin: self.origin,
                #[cfg(feature = "controller")]
                copies_faults: Arc::clone(&self.copies_faults),
                #[cfg(feature = "controller")]
                copies,
            }
        };
        #[cfg(not(feature = "in-process"))]
        let next = {
            let (standing, offered) = (self.spec.generation(), spec.generation());
            if offered <= standing {
                return Err(StaleGeneration { standing, offered });
            }
            spec.engine().succeed(self.spec.engine());
            Self { spec }
        };
        Ok(next)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn copies(&self) -> Option<&Arc<Self>> {
        self.copies.as_ref()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn keeps_loads(&self) -> bool {
        self.spec.engine().keeps_loads() || self.copies.as_deref().is_some_and(Self::keeps_loads)
    }

    #[cfg(not(feature = "controller"))]
    pub(crate) fn tell_built_new(&self, word: &Membership<'_>) {
        #[cfg(feature = "in-process")]
        self.engine.on_membership_built_new(word);
        #[cfg(not(feature = "in-process"))]
        self.spec.engine().on_membership(word);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn tell_built_new_controller(
        &self,
        word: &Membership<'_>,
        mut revisions: Vec<(WorkerId, u64)>,
        generation: u64,
        notify: Arc<watch::Sender<u64>>,
    ) {
        let live_k = self.spec.engine().keeps_loads();
        let copy_k = self.copies.as_deref().is_some_and(Self::keeps_loads);
        let gate = GenNotify::new(notify, u64::from(live_k) + u64::from(copy_k));
        if let Some(copies) = &self.copies {
            let revs = match (copy_k, live_k) {
                (true, true) => revisions.clone(),
                (true, false) => std::mem::take(&mut revisions),
                (false, _) => Vec::new(),
            };
            let n = copy_k.then(|| gate.clone());
            copies
                .engine
                .on_membership_built_new_controller(word, revs, generation, n);
        }
        let n = (!copy_k || live_k).then_some(gate);
        self.engine
            .on_membership_built_new_controller(word, revisions, generation, n);
    }

    #[cfg(feature = "controller")]
    pub(crate) fn drain_keepers(&self) {
        if let Some(copies) = &self.copies {
            copies.engine.drain_keepers();
        }
        self.engine.drain_keepers();
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(any(feature = "controller", test)),
        expect(dead_code, reason = "a controller's deciding thread asks it")
    )]
    pub(crate) fn front(&self) -> Loaded<'_, '_> {
        self.spec.under(&self.engine)
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(
            clippy::unused_self,
            reason = "a build without the front holds no count"
        )
    )]
    pub(crate) fn faults(&self) -> EngineFaults {
        #[cfg(feature = "in-process")]
        let held = self.engine.held_faults();
        #[cfg(not(feature = "in-process"))]
        let held = [0; 3];
        engine_faults(held)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn copies_faults(&self) -> EngineFaults {
        engine_faults(self.copies_faults.read())
    }

    /// Call under the workers lock.
    #[cfg(not(feature = "controller"))]
    pub(crate) fn on_membership(&self, word: &Membership<'_>) {
        #[cfg(feature = "in-process")]
        self.engine.on_membership(word);
        #[cfg(not(feature = "in-process"))]
        self.spec.engine().on_membership(word);
    }

    /// Call under the workers lock.
    #[cfg(feature = "controller")]
    pub(crate) fn on_membership_revised(&self, word: &Membership<'_>, rev: RevisionChange) {
        if let Some(copies) = &self.copies {
            let copy_rev = if matches!(rev, RevisionChange::Snapshot(_)) && !copies.keeps_loads() {
                RevisionChange::Snapshot(Vec::new())
            } else {
                rev.clone()
            };
            copies.engine.on_membership_revised(word, copy_rev);
        }
        self.engine.on_membership_revised(word, rev);
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's tick asks it")
    )]
    pub(crate) fn sweep(&self, now: Instant) {
        self.engine.upkeep(now);
        #[cfg(feature = "controller")]
        if let Some(copies) = &self.copies {
            copies.engine.upkeep(now);
        }
    }

    #[cfg(feature = "controller")]
    pub(crate) fn preconvert_loads(
        &self,
        loads: &Arc<LoadSnapshot>,
        now: Instant,
        keeps: Option<bool>,
        mut after: impl FnMut(bool),
    ) {
        let mut s = [Some(self), self.copies.as_deref()].map(|a| {
            a.filter(|a| keeps != Some(!a.spec.engine().keeps_loads()))
                .map(|a| (a, a.engine.stage_preconvert(loads, now)))
        });
        let step = |m, (a, x): &mut (&Self, _)| m | a.engine.finish_staged_pass(x);
        let _ = (0..CATCHUP_PASSES).all(|_| s.iter_mut().flatten().fold(false, step));
        for (i, x) in s.into_iter().enumerate() {
            let _ = x.map(|(a, x)| (a.engine.publish_staged(x), after(i == 1)));
        }
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's read of its load monitor asks it")
    )]
    pub(crate) fn reported(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        self.engine.reported(loads, now);
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's task awaits it")
    )]
    pub(crate) fn ticket_wake(&self) -> Arc<Notify> {
        self.engine.ticket_wake()
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's task asks it")
    )]
    pub(crate) fn wake_tickets(&self, now: Instant) {
        self.engine.wake_tickets(now);
    }

    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's metrics page asks it")
    )]
    pub(crate) fn render_series(&self, out: &mut String) {
        self.engine.render_admissions(out);
        #[cfg(feature = "controller")]
        self.engine.render_preempt_tries(out);
        self.engine.render_hosts(out);
        self.engine.render_sessions(out);
    }
}

impl Deref for Applied {
    type Target = AppliedSpec;

    fn deref(&self) -> &AppliedSpec {
        &self.spec
    }
}

// Keep `cfg(test)` separate so the test lints recognize this module.
#[cfg(test)]
#[cfg(feature = "in-process")]
#[path = "../../tests/unit/store/applied/tests.rs"]
mod tests;
