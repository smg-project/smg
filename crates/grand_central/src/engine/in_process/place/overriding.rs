//! A request that names its profile: under a binding that says `override: allowed`, the named
//! profile decides it in place of the binding's own ([`InProcess::place_overriding`]).
//!
//! The engine holds, for each such binding and each profile it could name, the document in force
//! with that binding's `profile` written as that profile ([`InForce::named`]), sharing its stage
//! objects and session table. The request is placed under that document by the road
//! [`InProcess::place`] takes, so every step of its decision reads one profile.
//!
//! One name speaks for both sides of a pair. A pair is decided more than once
//! ([`Placement::decode_again`]), so its placement keeps the name, by the name's number in the
//! process.
//!
//! [`InForce::named`]: crate::engine::in_process::document::InForce::named

use super::{
    declined, encode, naming_peer, pair, placed_under, single, Call, Made, PlaceRequest, Unplaced,
};
use crate::{
    engine::{
        decision::{ShedReason, PROFILE_OVERRIDE},
        decision_engine::DecisionRefused,
        in_process::{
            document::{InForce, Nameable},
            lists::LentList,
            Loaded,
        },
        prompt_hashes::PromptHashes,
        InProcess, WorkerLists,
    },
    tracking::Placement,
};

impl InProcess {
    /// A host that calls this says so on the catalog
    /// ([`StageRegistry::naming_profiles`](crate::stages::StageRegistry::naming_profiles));
    /// otherwise the validator refuses `override: allowed`.
    pub fn place_overriding<'a>(
        &'static self,
        request: &PlaceRequest<'a>,
        profile: &[u8],
    ) -> Result<Placement<'a>, Unplaced> {
        let (one, pair) = match request.lists {
            WorkerLists::None => (None, None),
            WorkerLists::Single(list) => (Some(list), None),
            WorkerLists::Pair(ref lists) => (None, Some(lists)),
            WorkerLists::Encode(ref lists) => (Some(lists.encoders), Some(&lists.pair)),
        };
        // Items beside any other lists are declined where `place` reads them.
        let stray = request.encode.is_some() && !matches!(request.lists, WorkerLists::Encode(_));
        if profile.is_empty() || stray {
            return self.place(request);
        }
        let document = self.in_force();
        // The call counts its own refusals.
        let named = self.named_under(&document, request, profile);
        let (named, held) = named.inspect_err(|unplaced| self.count_unplaced(unplaced))?;
        let (decides, kept) = match named {
            // A second read could find another document, whose binding names another profile.
            None => (&*document, None),
            Some((None, number)) => (&*document, number.filter(|_| pair.is_some())),
            Some((Some(named), number)) => {
                // A pair's later decision goes by the name its placement keeps, so a pair whose
                // name has no number is declined.
                if pair.is_some() && number.is_none() {
                    let declined = declined(PROFILE_OVERRIDE);
                    self.count_unplaced(&declined);
                    return Err(declined);
                }
                let sides = pair.map(|pair| [pair.prefill, pair.decode]);
                let lists = one.into_iter().chain(sides.into_iter().flatten());
                let read = self.in_force_first(&document, lists);
                read.map_err(Unplaced::Refused)?;
                (named, number)
            }
        };
        let own = self.under(decides).for_request(request);
        let placed = match held {
            None => placed_under(own, request),
            Some(held) => placed_by_count(own, request, held),
        };
        let placed = naming_peer(own, request, placed);
        if let Err(Unplaced::Shed { reason, .. }) = placed {
            if reason == ShedReason::Saturated {
                super::super::refusal::told_overload(request.refusal_block_kept);
            }
        }
        #[cfg(feature = "follower")]
        let placed = self.marked(request.without_controller, placed);
        // A match, not `?`: a shed is counted on the other arm.
        let mut placement = match placed {
            Ok(placement) => placement,
            Err(unplaced) => {
                self.count_unplaced(&unplaced);
                return Err(unplaced);
            }
        };
        placement.named = kept;
        Ok(placement)
    }

    #[inline]
    pub(super) fn named_under<'d>(
        &'static self,
        document: &'d InForce,
        request: &PlaceRequest<'_>,
        profile: &[u8],
    ) -> Result<(Option<Nameable<'d>>, Option<u32>), Unplaced> {
        let (binding, held) = self.naming_binding(document, request)?;
        match binding.map(|binding| document.named(binding, profile)) {
            Some(Ok(named)) => Ok((named, held)),
            Some(Err(_)) => Err(declined(PROFILE_OVERRIDE)),
            None => Ok((None, held)),
        }
    }

    #[inline]
    pub(super) fn naming_binding(
        &'static self,
        document: &InForce,
        request: &PlaceRequest<'_>,
    ) -> Result<(Option<u32>, Option<u32>), Unplaced> {
        let engine = document.spec.engine();
        match engine.binding_position(request.model, request.phase()) {
            None if engine.names_any() && engine.matches_requests() => {
                self.taker_of(document, request)
            }
            found => Ok((found, None)),
        }
    }

    #[inline]
    pub(super) fn in_force_first<'a>(
        &self,
        document: &InForce,
        lists: impl IntoIterator<Item = LentList<'a>>,
    ) -> Result<(), DecisionRefused> {
        let in_force = self.under(document);
        self.caught(|| {
            for list in lists {
                in_force.members_of(list);
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    fn taker_of(
        &'static self,
        document: &InForce,
        request: &PlaceRequest<'_>,
    ) -> Result<(Option<u32>, Option<u32>), Unplaced> {
        let maker = Made::new(self, request, &[]);
        let found = self.taker_by(document, &maker).map_err(Unplaced::Refused)?;
        let held = maker.hashes.get().and_then(PromptHashes::held_tokens);
        Ok((found, held))
    }

    pub(super) fn taker_by(
        &self,
        document: &InForce,
        maker: &Made<'_, '_>,
    ) -> Result<Option<u32>, DecisionRefused> {
        self.caught(|| {
            let facts = maker.matched(&document.spec);
            let engine = document.spec.engine();
            Ok(engine.binding_position_of(&facts, facts.phase))
        })
    }
}

/// The placing would estimate the request a second time by `own`'s depth of hashes; two estimates
/// could find two bindings.
#[cold]
#[inline(never)]
fn placed_by_count<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    held: u32,
) -> Result<Placement<'a>, Unplaced> {
    let _made = own.band_made(request, true);
    let spec = &own.document.spec;
    let listed = !matches!(request.lists, WorkerLists::None);
    let numbered = || super::target::number(own, request).map(|named| named.is_some());
    if !listed || (spec.names_target() && numbered().map_err(Unplaced::Refused)?) {
        return placed_under(own, request);
    }
    let mut call = Call::default();
    let kept = own.caught(|| {
        let maker = Made::asked(own, request, &call);
        maker.hashes_of_call(spec, false).keep_held_tokens(held);
        Ok(())
    });
    kept.map_err(Unplaced::Refused)?;
    match request.lists {
        WorkerLists::Single(list) => single(own, request, Some(list), &mut call),
        WorkerLists::Pair(ref lists) => pair::place(own, request, lists, &mut call),
        WorkerLists::Encode(ref lists) => encode::three_in(own, request, lists, &mut call),
        WorkerLists::None => placed_under(own, request),
    }
}
