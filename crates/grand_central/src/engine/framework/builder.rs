//! [`Engine::builder`] fixes the stage table number at the start of a build.

use std::sync::Arc;

use super::{Binding, Engine, Profile};
use crate::{
    document::spec::Needs,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

pub(crate) struct EngineBuilder {
    profiles: Vec<Profile>,
    sent_credits: Vec<Arc<DispatchCredit>>,
    sent_of: Vec<Option<usize>>,
    profile_sizes_sends: Vec<bool>,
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
            profile_sizes_sends: Vec::new(),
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
        self.sent_of.push(read);
        self.profile_sizes_sends.push(sizes_sends);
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
        let mut forwarded = Vec::new();
        for profile in &build.profiles {
            for weighted in &profile.scorers {
                weighted
                    .scorer
                    .forwarded_lease_plugins(&mut |id| forwarded.push(id));
            }
            profile
                .picker
                .forwarded_lease_plugins(&mut |id| forwarded.push(id));
        }
        let has = |id: usize| forwarded.contains(&id);
        let mut profile_sizes_sends = build.profile_sizes_sends;
        for (profile, sizes) in build.profiles.iter().zip(&mut profile_sizes_sends) {
            if !*sizes {
                *sizes = profile
                    .filters
                    .iter()
                    .any(|filter| filter.sizes_leases_when(&has));
            }
        }
        let mut engine = Self::new(build.profiles, bindings, generation, needs);
        engine.sent_credits = build.sent_credits;
        engine.profile_sizes_sends = profile_sizes_sends.into_boxed_slice();
        engine.count_sends();
        engine.made_by_a_catalog();
        engine.leave_unasked(&build.sent_of);
        #[cfg(feature = "in-process")]
        {
            engine.sent_of = build.sent_of;
            engine.stage_table = Some(build.stage_table);
            engine.rows_said(build.stage_table != 0);
        }
        engine
    }
}
