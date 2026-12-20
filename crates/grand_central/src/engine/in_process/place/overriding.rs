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

use super::{declined, encode, pair, placed_under, single, Call, Made, PlaceRequest, Unplaced};
use crate::{
    engine::{
        decision::PROFILE_OVERRIDE,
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
    /// [`Self::place`] for a request that names the profile to decide it. `profile` is that name,
    /// as the document writes a profile's. A host that calls this says so on the catalog its
    /// documents are validated over
    /// ([`StageRegistry::naming_profiles`](crate::stages::StageRegistry::naming_profiles)); over
    /// any other the validator refuses `override: allowed`.
    ///
    /// - Under a binding that says `override: allowed`, the named profile decides the request, as
    ///   the document in force would with that binding's `profile` written as the named one. The
    ///   binding's sessions rule, routing-value sources, overload block and shadow stay; its
    ///   canary draws no such request.
    /// - A request over a pair's two lists, or an encode request's three, is decided by the named
    ///   profile on its prefill and decode sides; so is one that names the profile of one side.
    ///   An encode request's encoders are picked by the binding's own encode side.
    /// - Under a binding that does not say so (`locked` is a binding's default), the name is
    ///   ignored and the request is placed as [`Self::place`] places it; so is a request that
    ///   names its binding's own profile (a pair's binding has one where both sides hold one),
    ///   one whose name is empty, and one no binding takes. The binding's canary draws its share
    ///   of these.
    /// - Under a document a binding of which matches by a fact of the request, the binding whose
    ///   word counts is the one that takes the request.
    ///
    /// The call reads the document in force once, looks the name up in it and decides the request
    /// under it; a document put in force behind that read decides later calls. The placement
    /// ([`Placement::profile`]) and a kept decision ([`Self::explained`]) name the profile that
    /// decided. A word of the request's lease reaches every stage of the document that takes it.
    ///
    /// A pair's placement keeps the name, also where it is its binding's own profile. Its decode
    /// decided again ([`Placement::decode_again`]) goes by that name under the document in force
    /// at that call, which may write another profile on that binding; the caller hands the name
    /// no second time.
    ///
    /// The named profile's document makes its own value of a list once, at its first request over
    /// the list. A shed this call answers is counted once, as [`Self::place`] counts one: by its
    /// reason and by the name the call answers it under.
    ///
    /// # Errors
    ///
    /// [`Unplaced`], as [`Self::place`] answers it. The request is also
    /// declined by name
    /// ([`ShedReason::PolicyDeclined`](crate::engine::ShedReason::PolicyDeclined))
    /// under [`PROFILE_OVERRIDE`] where its binding says
    /// `override: allowed` and `profile` is the name of no profile that
    /// binding could name. The document writes none of that name, or the
    /// validator would refuse the document with the binding's `profile`
    /// written so: both sides of a pair's. The request takes the profile
    /// it names or none. So is a pair whose name the process has no number
    /// left for: its placement keeps the name by that number. The process
    /// numbers 65,535 distinct names a request may name. A pair that names
    /// its binding's own profile is placed there all the same, and keeps
    /// no name.
    pub fn place_overriding<'a>(
        &'static self,
        request: &PlaceRequest<'a>,
        profile: &[u8],
    ) -> Result<Placement<'a>, Unplaced> {
        // A single request's list or an encode request's encoders; a pair's two lists.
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
            // No binding takes the request, or its binding is locked: the document read above
            // decides it. A second read could find another document, whose binding names another
            // profile.
            None => (&*document, None),
            // The binding's own profile: the document read above decides it too. A pair's
            // placement keeps the name all the same, for its later decision; a name with no number
            // is kept nowhere, and that decision goes by the document in force at its call.
            Some((None, number)) => (&*document, number.filter(|_| pair.is_some())),
            Some((Some(named), number)) => {
                // A pair's later decision goes by the name its placement keeps, so a pair whose
                // name has no number is declined. No later decision of a single request reads the
                // name.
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

    /// What decides `request`, which names `profile`, under `document`: the document held for the
    /// name, beside the name's number ([`InForce::named`]). The name of the binding's own profile
    /// answers its number and no document: `document` itself decides. `None` where `document`
    /// decides and the name counts for nothing: no binding takes the request, or its binding is
    /// locked. The binding is the one [`Self::naming_binding`] finds, beside the count its lookup
    /// took, where it took one.
    ///
    /// # Errors
    ///
    /// The request's decline under [`PROFILE_OVERRIDE`], where its binding says
    /// `override: allowed` and cannot take the name. What the lookup of the request's binding was
    /// refused for, under the engine's catch.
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

    /// The place of the binding whose word counts for a name `request` states under `document`:
    /// the one that takes the request. A pair its controller placed reads its name's number under
    /// that binding too ([`InForce::named`]). Where no one binding answers for the request's
    /// model, it is found by the request's facts ([`Self::taker_of`]), only under a document that
    /// matches by a fact of a request and lets one name its profile; the count that lookup took
    /// for the estimated uncached tokens stands beside the place, none where no such lookup ran.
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

    /// Reads each of `lists` under `document`, the one in force, ahead of a decision under a
    /// document held for a name, so a list's cell keeps the value the document in force took
    /// first and [`Self::place`] finds it at one compare. Runs under the engine's catch.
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

    /// The place of the binding that takes `request` under `document`, by what a binding's match
    /// reads of the request ([`Engine::binding_position_of`]): the lookup of a request whose
    /// model's first binding asks a fact of it. The facts are stated as the request's making
    /// states them (`Made::matched`), under the engine's catch; no request is made for the lookup.
    ///
    /// The request's decision finds its binding again, under the document held for the name. The
    /// two findings agree: the documents differ in one binding's profile alone, and a binding's
    /// match reads the prompt's size, the tenant, the band and a header of the view, none of
    /// which a profile makes.
    ///
    /// A match by the estimated uncached tokens reads more: the model's index, which moves
    /// between two lookups, by a depth of hashes each document has its own. So the count this
    /// lookup took is answered beside the place, and the request's placing states it and takes
    /// none ([`placed_by_count`]): one estimate a call. None where the lookup took none: under a
    /// document that matches by no estimate, and for a request estimated whole. A request that
    /// names its worker by number is asked no list and its count is zero (`Made::held_tokens`):
    /// the binding its whole prompt finds is the one whose word counts for its name.
    ///
    /// [`Engine::binding_position_of`]: crate::engine::framework::Engine::binding_position_of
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

    /// [`Self::taker_of`] for a call that holds its request's maker: the facts are stated off
    /// `maker`, under the engine's catch.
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

/// [`placed_under`] for a request whose binding the lookup of its name found by the request's
/// estimated uncached tokens ([`InProcess::taker_of`]): `held` is the count that lookup took.
/// The placing reads `own`, which may be the document held for the name, and would estimate the
/// request a second time, by that document's own depth of hashes; two estimates could find two
/// bindings.
///
/// So the call's one value of the prompt's hashes is made here, as the estimate itself makes it
/// under `own` ([`Made::estimated`]), and keeps `held`. Every statement of the call then reads
/// that count and asks no list ([`Made::held_tokens`]).
///
/// A pair is asked its decision over its two lists, and an encode request over its three
/// ([`encode::three_in`]). A single request is asked over its one list ([`single`]), not the
/// first ask `own` makes of a single request: that ask is of the places a pick, a draw or a key's
/// word decides ahead of a request's making, and no such ask answers this request, because no
/// one binding takes its model's every request.
///
/// A request that names its worker by the spec's target source
/// ([`target::number`](super::target::number)) is [`placed_under`]'s: the lookup of its name took
/// no estimate and no statement of its call takes one, so `held` is zero. So is a request over
/// no list. Under a document that states a priority or reads one, the request's band is made as
/// [`placed_under`] does (`Loaded::make_band`).
///
/// Out of line and cold: a request that names no profile, and one whose binding no estimate
/// found, run none of it.
///
/// [`single`]: fn@single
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
