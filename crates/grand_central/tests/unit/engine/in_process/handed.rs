//! In the library test program an entry takes its maker behind `dyn` and hands it on as [`Handed`],
//! so the decision compiles once for all makers.

use std::sync::Arc;

use smg_worker::load::state::LoadSnapshot;

use super::{LendsLists, WorkerLists};
use crate::{
    document::spec::AppliedSpec,
    engine::{
        decision::Target,
        decision_engine::{Plain, Request, RequestMaker, TextKey, TokenKey},
        records::StalledMask,
        view::SessionCountedUnder,
    },
    policies::consistent_hashing::LentRing,
};

pub(super) struct Handed<'a>(pub(super) &'a dyn LendsLists);

#[deny(
    clippy::missing_trait_methods,
    reason = "a provided method left out here would answer for every case's maker with the trait's default"
)]
impl RequestMaker for Handed<'_> {
    fn model(&self) -> &str {
        self.0.model()
    }

    fn make<'w>(&'w self, spec: &'w AppliedSpec) -> Request<'w> {
        self.0.make(spec)
    }

    fn shadow_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        shadow: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        self.0.shadow_ring(spec, shadow)
    }

    fn canary_ring<'w>(
        &'w self,
        spec: &'w AppliedSpec,
        canary: u16,
    ) -> Option<(&'w dyn LentRing, &'w [u64])> {
        self.0.canary_ring(spec, canary)
    }

    fn plain(&self) -> Option<Plain> {
        self.0.plain()
    }

    fn states_session_key(&self, spec: &AppliedSpec) -> bool {
        self.0.states_session_key(spec)
    }

    fn states_client_key(&self, spec: &AppliedSpec) -> bool {
        self.0.states_client_key(spec)
    }

    fn prompt_chars(&self) -> u32 {
        self.0.prompt_chars()
    }

    fn prompt_bytes(&self) -> u32 {
        self.0.prompt_bytes()
    }

    fn request_id<'w>(&'w self, spec: &'w AppliedSpec) -> &'w [u8] {
        self.0.request_id(spec)
    }

    fn explain_id(&self) -> &[u8] {
        self.0.explain_id()
    }

    fn session_counted_under(&self) -> SessionCountedUnder {
        self.0.session_counted_under()
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        self.0.loads()
    }

    fn token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.0.token_key(page)
    }

    fn prefill_token_key(&self, page: usize) -> Option<TokenKey<'_>> {
        self.0.prefill_token_key(page)
    }

    fn event_seed(&self) -> u64 {
        self.0.event_seed()
    }

    fn text_key(&self) -> Option<TextKey<'_>> {
        self.0.text_key()
    }

    fn sends_to(&self, target: &Target) -> bool {
        self.0.sends_to(target)
    }

    fn sends_to_encoder(&self, position: u32) -> bool {
        self.0.sends_to_encoder(position)
    }

    fn stalled_mask(&self) -> Option<&StalledMask> {
        self.0.stalled_mask()
    }
}

#[deny(
    clippy::missing_trait_methods,
    reason = "a provided method left out here would answer for every case's maker with the trait's default"
)]
impl LendsLists for Handed<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        self.0.workers()
    }
}
