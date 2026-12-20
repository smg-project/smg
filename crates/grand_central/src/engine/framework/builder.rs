//! [`Engine::builder`] fixes the stage table number at the start of a build.

use std::sync::Arc;

use parking_lot::RwLock;

use super::{Binding, Engine, Profile};
use crate::{
    document::spec::Needs,
    policies::consistent_hashing::Ring,
    tracking::dispatch_credit::{DispatchCredit, SentSettings},
};

pub(crate) struct EngineBuilder {
    profiles: Vec<Profile>,
    sent_credits: Vec<Arc<DispatchCredit>>,
    sent_of: Vec<Option<usize>>,
    rings: Vec<(usize, Arc<RwLock<Ring>>)>,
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
            rings: Vec::new(),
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

    pub(crate) fn push_ring(&mut self, ring: Arc<RwLock<Ring>>) {
        self.rings.push((self.profiles.len(), ring));
    }

    pub(crate) fn push(&mut self, profile: Profile, asked: Option<Arc<DispatchCredit>>) {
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
        engine.sent_credits = build.sent_credits;
        engine.rings = build.rings.into_boxed_slice();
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
