use std::sync::Arc;

use dashmap::DashMap;
use llm_tokenizer::{registry::TokenizerEntry, traits::Tokenizer, TokenizerRegistry};
use parking_lot::Mutex;
use rustc_hash::FxBuildHasher;

use crate::routers::grpc::multimodal::MultimodalModelConfig;

/// Immutable snapshot of one tokenizer registration, read in one lookup on requests.
#[cfg_attr(not(test), expect(dead_code, reason = "for #12951"))]
pub(crate) struct PublishedTokenizer {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) source: String,
    pub(crate) config_source: String,
    pub(crate) tokenizer: Arc<dyn Tokenizer>,
    pub(crate) chat_template: Option<String>,
    pub(crate) worker_owned: bool,
    pub(crate) multimodal: Option<Arc<MultimodalModelConfig>>,
}

/// Lock-free request-path read map of published bundles; writers serialize via `write_lock`.
pub(crate) struct PublishedTokenizers {
    by_name: DashMap<String, Arc<PublishedTokenizer>, FxBuildHasher>,
    by_id: DashMap<String, Arc<PublishedTokenizer>, FxBuildHasher>,
    registry: Arc<TokenizerRegistry>,
    write_lock: Mutex<()>,
}

impl PublishedTokenizers {
    pub(crate) fn new(registry: Arc<TokenizerRegistry>) -> Self {
        Self {
            by_name: DashMap::with_hasher(FxBuildHasher),
            by_id: DashMap::with_hasher(FxBuildHasher),
            registry,
            write_lock: Mutex::new(()),
        }
    }

    pub(crate) fn get(&self, key: &str) -> Option<Arc<PublishedTokenizer>> {
        if let Some(e) = self.by_name.get(key).or_else(|| self.by_id.get(key)) {
            return Some(Arc::clone(&e));
        }
        let r = &self.registry;
        let e = r.get_by_name(key).or_else(|| r.get_by_id(key))?;
        Some(Arc::new(PublishedTokenizer {
            id: e.id,
            name: e.name,
            config_source: e.source.clone(),
            source: e.source,
            tokenizer: e.tokenizer,
            chat_template: None,
            worker_owned: false,
            multimodal: None,
        }))
    }

    /// Publish `entry` while `registry` still maps `entry.name` to `entry.id`.
    pub(crate) fn publish(&self, entry: Arc<PublishedTokenizer>) -> bool {
        let _guard = self.write_lock.lock();
        let live = self.registry.get_by_name(&entry.name);
        if !live.is_some_and(|l| l.id == entry.id) {
            return false;
        }
        self.by_id.insert(entry.id.clone(), Arc::clone(&entry));
        self.by_name.insert(entry.name.clone(), entry);
        true
    }

    pub(crate) fn remove_with(
        &self,
        remove: impl FnOnce(&TokenizerRegistry) -> Option<TokenizerEntry>,
    ) -> Option<(TokenizerEntry, Option<Arc<PublishedTokenizer>>)> {
        let _guard = self.write_lock.lock();
        let e = remove(&self.registry)?;
        self.by_name.remove_if(&e.name, |_, c| c.id == e.id);
        Some((e.clone(), self.by_id.remove(&e.id).map(|(_, v)| v)))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/workflow/published_tokenizers/tests.rs"]
mod tests;
