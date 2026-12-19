//! Each published world keeps the spec its decisions run under (`Applied::front`).
//! With `in-process`, one engine owns stage state for the store's lifetime. Each spec
//! is validated once. Lease issue, dispatch and end go to the deciding stages still
//! in force or the parts that forward to surviving state. The store dates leases
//! when it reads their file. The engine uses the store's clock origin across specs.
//!
//! The engine runs no task here. The store forwards membership changes via
//! [`Applied::on_membership`]. The host drives `Applied::sweep` and `Applied::reported`.

#[cfg(feature = "in-process")]
use std::sync::Arc;
use std::{ops::Deref, time::Instant};

#[cfg(feature = "in-process")]
use smg_worker::load::state::LoadSnapshot;

#[cfg(feature = "in-process")]
use crate::engine::in_process::{InProcess, Loaded, SpecHandle};
#[cfg(not(feature = "in-process"))]
use crate::stages::Lifecycle;
use crate::{document::spec::AppliedSpec, store::StaleGeneration, tracking::lease::Membership};

/// Panics caught by the engine over the store's lifetime.
/// [`MemoryStore::stats`](crate::store::MemoryStore::stats) includes panics under
/// replaced specs still held by decisions. All three counts are zero without `in-process`.
/// The host catches lease callback panics separately. Those that unwind the calling
/// decision count with requests that got no decision. The rest count in
/// [`MemoryStore::lifecycle_faults`](crate::store::MemoryStore::lifecycle_faults).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EngineFaults {
    /// Panics in whole decisions or in shadow profiles alongside a surviving live decision.
    pub decisions: u64,
    /// Panics in stage callbacks for membership changes.
    pub events: u64,
    /// Panics during upkeep or load snapshot reads.
    pub upkeep: u64,
}

/// A counted spec handle on the store's engine, or the spec alone without `in-process`.
/// The writer retains a replaced spec until the next apply. Worlds published under it
/// may keep it longer. Decisions hold the spec only through their world, so only
/// a thread applying a spec or publishing a world frees retired stages.
#[derive(Debug)]
pub(crate) struct Applied {
    #[cfg(feature = "in-process")]
    engine: Arc<InProcess>,
    #[cfg(feature = "in-process")]
    spec: SpecHandle,
    #[cfg(not(feature = "in-process"))]
    spec: AppliedSpec,
}

impl Applied {
    /// The store starts with [`AppliedSpec::unbound`]. Pass the store clock's origin.
    pub(crate) fn unbound(origin: Instant) -> Self {
        let spec = AppliedSpec::unbound();
        #[cfg(feature = "in-process")]
        let applied = {
            let engine = Arc::new(InProcess::with_origin(spec, origin));
            let spec = engine.spec();
            Self { engine, spec }
        };
        #[cfg(not(feature = "in-process"))]
        let applied = {
            let _ = origin;
            Self { spec }
        };
        applied
    }

    /// Take the workers lock then the loads lock. With both held, call this after the
    /// last check that can refuse the generation. Publish the spec on success.
    /// The locks exclude another apply between the engine switch and the spec read.
    /// With `in-process`, direct engine reads see the switch immediately.
    /// `InProcess::apply` preserves sessions, sent prefixes and unchanged profiles'
    /// stages by its own rules. Without it, no stage survives and send counts pass
    /// through [`Engine::succeed`](crate::engine::Engine::succeed).
    ///
    /// # Errors
    ///
    /// [`StaleGeneration`] where `spec`'s number is not above this
    /// document's. Nothing changes then.
    pub(crate) fn next(&self, spec: AppliedSpec) -> Result<Self, StaleGeneration> {
        #[cfg(feature = "in-process")]
        let next = {
            self.engine.apply(spec)?;
            Self {
                engine: Arc::clone(&self.engine),
                spec: self.engine.spec(),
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

    /// At apply, replay membership while this spec is in force. With `in-process`,
    /// `InProcess::on_membership_built_new` tells the session table and only the stages
    /// and send counts built under this generation. Retained stages already heard each
    /// member. The engine catches and counts stage panics so apply can continue.
    /// Without the front, every stage hears the list without a catch.
    pub(crate) fn tell_built_new(&self, word: &Membership<'_>) {
        #[cfg(feature = "in-process")]
        self.engine.on_membership_built_new(word);
        #[cfg(not(feature = "in-process"))]
        self.spec.engine().on_membership(word);
    }

    /// Borrows the world's spec without another counted reference, even after a later apply.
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
        let [decisions, events, upkeep] = self.engine.held_faults();
        #[cfg(not(feature = "in-process"))]
        let [decisions, events, upkeep] = [0; 3];
        EngineFaults {
            decisions,
            events,
            upkeep,
        }
    }

    /// Call under the workers lock. With `in-process`, sent-prefix records hear the change
    /// before the engine of the spec in force, regardless of this handle's spec.
    /// The engine catches and counts stage panics so the write can continue.
    /// Otherwise only this spec's engine hears the change, without a catch.
    pub(crate) fn on_membership(&self, word: &Membership<'_>) {
        #[cfg(feature = "in-process")]
        self.engine.on_membership(word);
        #[cfg(not(feature = "in-process"))]
        self.spec.engine().on_membership(word);
    }

    /// Call on each controller presence sweep (one tenth of the grace period, at least
    /// 1 ms, normally once a second like the gateway task). The engine catches upkeep
    /// panics. Upkeep includes expiring sessions and advancing pending sent-prefix work.
    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's tick asks it")
    )]
    pub(crate) fn sweep(&self, now: Instant) {
        self.engine.upkeep(now);
    }

    /// The controller forwards each snapshot it reads from the load monitor, as the
    /// gateway task does. The engine catches panics as active admission limits account
    /// for each worker with a new report in `loads`.
    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's read of its load monitor asks it")
    )]
    pub(crate) fn reported(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        self.engine.reported(loads, now);
    }

    /// Includes active admissions from the spec in force regardless of this handle,
    /// the engine's sheds, the last reported host count and full-session-table refusals.
    /// The controller's recorder supplies both spec series from its own source.
    #[cfg(feature = "in-process")]
    #[cfg_attr(
        not(feature = "controller"),
        expect(dead_code, reason = "a controller's metrics page asks it")
    )]
    pub(crate) fn render_series(&self, out: &mut String) {
        self.engine.render_admissions(out);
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
