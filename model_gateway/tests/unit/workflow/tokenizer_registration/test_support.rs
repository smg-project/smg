use dashmap::mapref::one::RefMut;

use super::{ModelLoadState, TokenizerLoadFailure, TokenizerLoadFailures};

/// A directory holding a small real tokenizer (a two-token WordLevel
/// `tokenizer.json`): a source the registration step loads from disk.
pub(crate) fn tokenizer_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
                "decoder": null, "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1},
                "unk_token": "<unk>"}}"#,
    )
    .unwrap();
    dir
}

pub(crate) struct FailureEntryLock<'a>(RefMut<'a, String, ModelLoadState>);

impl FailureEntryLock<'_> {
    pub(crate) fn set_failure(&mut self, failure: TokenizerLoadFailure) {
        self.0.failure = Some(failure);
    }
}

pub(crate) fn lock_failure_entry<'a>(
    failures: &'a TokenizerLoadFailures,
    model: &str,
) -> FailureEntryLock<'a> {
    FailureEntryLock(failures.by_model.entry(model.to_owned()).or_default())
}

pub(crate) fn model_on_other_shard(failures: &TokenizerLoadFailures, model: &str) -> String {
    let guard = failures.by_model.entry(model.to_owned()).or_default();
    let found = (0..1024)
        .map(|idx| format!("shard-sentinel-{idx}"))
        .find(|candidate| {
            !matches!(
                failures.by_model.try_get(candidate),
                dashmap::try_result::TryResult::Locked
            )
        });
    drop(guard);
    failures.forget_if_blank(model);
    found.expect("no model name hashed to a different DashMap shard")
}

impl TokenizerLoadFailures {
    pub(crate) fn in_flight_count(&self, model: &str) -> u32 {
        self.by_model.get(model).map_or(0, |s| s.in_flight)
    }

    pub(crate) fn pending_restore_count(&self, model: &str) -> u32 {
        self.by_model.get(model).map_or(0, |s| s.pending_restores)
    }

    pub(crate) fn active_candidate_count(&self, model: &str) -> usize {
        self.by_model
            .get(model)
            .map_or(0, |s| s.active_candidates.len())
    }

    pub(crate) fn pending_recovery_count(&self, model: &str) -> usize {
        self.by_model
            .get(model)
            .map_or(0, |s| s.pending_recoveries.len())
    }

    pub(crate) fn terminal_failure(&self, model: &str) -> Option<TokenizerLoadFailure> {
        self.by_model.get(model).and_then(|s| s.failure.clone())
    }

    pub(crate) fn is_entry_locked(&self, model: &str) -> bool {
        matches!(
            self.by_model.try_get(model),
            dashmap::try_result::TryResult::Locked
        )
    }
}
