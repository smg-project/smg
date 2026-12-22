//! [`Engine::builder`] fixes the stage table number at the start of a build.

use std::sync::Arc;

use super::{Binding, Engine, Profile};
use crate::{
    document::spec::Needs,
    stages::lifecycle::forwarded_lease_plugins,
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::EventSet,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SentOf {
    None(bool),
    Credit(usize, bool),
}

const _: () = assert!(size_of::<SentOf>() == size_of::<Option<usize>>());

impl SentOf {
    pub(super) const fn credit(self) -> Option<usize> {
        match self {
            Self::Credit(at, _) => Some(at),
            Self::None(_) => None,
        }
    }

    const fn sizes_sends(self) -> bool {
        match self {
            Self::None(sizes) | Self::Credit(_, sizes) => sizes,
        }
    }
}

pub(crate) struct EngineBuilder {
    profiles: Vec<Profile>,
    sent_credits: Vec<Arc<DispatchCredit>>,
    sent_of: Vec<SentOf>,
    #[cfg(feature = "in-process")]
    stage_table: u64,
}

impl EngineBuilder {
    fn new(stage_table: u64) -> Self {
        #[cfg(not(feature = "in-process"))]
        let _ = stage_table;
        Self {
            profiles: Vec::new(),
            sent_credits: Vec::new(),
            sent_of: Vec::new(),
            #[cfg(feature = "in-process")]
            stage_table,
        }
    }

    /// Reuse the count for matching settings. The engine reports each counted send to
    /// every count, so separate counts for the same settings would duplicate the work.
    pub(crate) fn sent_under(&self, settings: SentSettings) -> Option<Arc<DispatchCredit>> {
        let mut counts = self.sent_credits.iter();
        counts.find(|count| count.settings == settings).cloned()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn count_sent(&mut self, settings: SentSettings) -> Arc<DispatchCredit> {
        let count = self.sent_under(settings);
        count.unwrap_or_else(|| {
            let count = Arc::new(DispatchCredit::new(settings));
            self.sent_credits.push(Arc::clone(&count));
            count
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.profiles.len()
    }

    pub(crate) fn push(
        &mut self,
        profile: Profile,
        asked: Option<Arc<DispatchCredit>>,
        sizes_sends: bool,
    ) {
        let read = asked.map(|asked| {
            let listed = |count: &Arc<DispatchCredit>| Arc::ptr_eq(count, &asked);
            match self.sent_credits.iter().position(listed) {
                Some(place) => place,
                None => {
                    self.sent_credits.push(asked);
                    self.sent_credits.len() - 1
                }
            }
        });
        let sent = read.map_or(SentOf::None(sizes_sends), |at| {
            SentOf::Credit(at, sizes_sends)
        });
        self.sent_of.push(sent);
        self.profiles.push(profile);
    }
}

impl Engine {
    pub(crate) fn builder(stage_table: u64) -> EngineBuilder {
        EngineBuilder::new(stage_table)
    }

    /// In process, the stock table (zero) has no reader of per-row report ages, so rows need no age
    /// stamp; host stages and plugins use nonzero numbers.
    pub(crate) fn built(
        build: EngineBuilder,
        bindings: Vec<Binding>,
        generation: u64,
        needs: Needs,
    ) -> Self {
        let mut engine = Self::new(build.profiles, bindings, generation, needs);
        for (named, &sent) in engine.named_by.iter_mut().zip(&build.sent_of) {
            named.sizes_sends = sent.sizes_sends();
        }
        if engine.stages_hear.intersects(EventSet::LEASE) {
            let mut forwarded = Vec::new();
            for profile in &engine.profiles {
                for weighted in &profile.scorers {
                    forwarded_lease_plugins(&*weighted.scorer, &mut |id| forwarded.push(id));
                }
                forwarded_lease_plugins(&*profile.picker, &mut |id| forwarded.push(id));
            }
            if !forwarded.is_empty() {
                let has = |id: usize| forwarded.contains(&id);
                for (profile, named) in engine.profiles.iter().zip(&mut engine.named_by) {
                    if !named.sizes_sends {
                        named.sizes_sends = profile
                            .filters
                            .iter()
                            .any(|filter| filter.sizes_leases_when(&has));
                    }
                }
            }
        }
        engine.sent_credits = build.sent_credits;
        engine.count_sends();
        engine.made_by_a_catalog();
        engine.leave_unasked_by(build.sent_of.iter().map(|sent| sent.credit().is_some()));
        #[cfg(feature = "in-process")]
        {
            engine.sent_of = build.sent_of;
            engine.stage_table = Some(build.stage_table);
            engine.rows_said(build.stage_table != 0);
        }
        engine
    }
}
