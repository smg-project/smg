use std::{fs, path::Path, sync::atomic::Ordering::SeqCst, time::Instant};

use super::{DecisionSlot, Entry, Hand, LeaseId, MemoryStore, Said, Turn};

#[test]
fn a_store_holds_a_file_for_each_name_a_decider_can_take() {
    let store = MemoryStore::new().with_decision_slots(DecisionSlot::COUNT);
    assert_eq!(store.decision_slots(), DecisionSlot::COUNT);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "a host names 256 deciders at most, not 257")]
fn a_store_asked_for_a_file_past_the_slots_names_stops() {
    let _store = MemoryStore::new().with_decision_slots(DecisionSlot::COUNT + 1);
}

/// The hand-over's proof (`MemoryStore::settle`) reads one version's push and pop.
#[test]
fn the_lock_file_holds_the_crossbeam_queue_the_hand_over_was_proved_on() {
    let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
    let lock = fs::read_to_string(lock).expect("the workspace's lock file");
    let versions: Vec<&str> = lock
        .lines()
        .zip(lock.lines().skip(1))
        .filter(|(name, _)| *name == r#"name = "crossbeam-queue""#)
        .filter_map(|(_, version)| version.strip_prefix("version = \"")?.strip_suffix('"'))
        .collect();
    assert_eq!(
        versions,
        ["0.3.14"],
        "the hand-over's proof at `MemoryStore::settle` stands on crossbeam-queue 0.3.14's \
         push and pop, not on its contract: read them again at the new version, then move this pin"
    );
}

impl MemoryStore {
    /// A hand whose read of the watch flag missed the clear of a rest lands its frame after the
    /// rest's last apply and stays in the ring. No test can force that read.
    pub(in crate::store::memory) fn hand_past_a_cleared_watch(
        &self,
        hand: &Hand,
        lease: LeaseId,
        said: Said,
    ) {
        let at = self.file_of(lease);
        let frame = (hand.gateway, lease, Entry::Said(said));
        let written = self.files[at].shown.hands.write(frame);
        assert!(written.is_ok(), "the case's ring has room");
        hand.mark(at);
    }

    pub(in crate::store::memory) fn sweep_in_steps(
        &self,
        at: usize,
        now: Instant,
        between: impl FnOnce() -> bool,
    ) -> (bool, Option<Option<Turn<'_>>>) {
        let Some(asked) = self.sweep_asked(at, now) else {
            return (false, None);
        };
        if !between() {
            return (true, None);
        }
        (true, Some(self.sweep_taken(asked)))
    }

    #[cfg(feature = "controller")]
    pub(in crate::store) fn between_count_and_pop(&self, at: usize, between: bool) {
        let taken = &self.files[at].progress.taken;
        let count = taken.load(SeqCst);
        taken.store(if between { count + 1 } else { count - 1 }, SeqCst);
    }

    pub(crate) fn watches(&self) -> usize {
        let files = self.files.iter();
        files.filter(|file| file.shown.watched.load(SeqCst)).count()
    }

    pub(crate) fn working(&self) -> usize {
        let files = self.files.iter();
        files.filter(|file| file.has_worker()).count()
    }

    #[cfg(feature = "controller")]
    fn clock_now(&self) -> Instant {
        self.origin
    }
}

#[cfg(feature = "controller")]
#[path = "cross_retry.rs"]
mod cross_retry;
