//! A request that names its profile: under a binding that says
//! `override: allowed`, the profile the request names decides it in place
//! of the binding's own ([`InProcess::place_overriding`]).
//!
//! The engine holds, for each such binding and each profile the binding
//! could name, the document in force with that binding's `profile` written
//! as that profile ([`InForce::named`]). The request is placed under that
//! document by the road [`InProcess::place`] takes, so every step of its
//! decision reads one profile. Those documents share the stage objects and
//! the session table of the document in force.
//!
//! One name speaks for both sides of a pair. A pair is decided more than
//! once ([`Placement::decode_again`]), so its placement keeps the name, by
//! the name's number in the process.
//!
//! [`InForce::named`]: crate::engine::in_process::document::InForce::named

use super::{
    attach_external_hit, declined, encode, pair, placed_under, single, Call, Made, PlaceRequest,
    Unplaced,
};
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
    /// [`Self::place`] for a request that names the profile to decide it.
    /// `profile` is that name, as the document writes a profile's. A host
    /// reads it where its client states it and hands it here.
    ///
    /// A host that calls this says so on the catalog its documents are
    /// validated over
    /// ([`StageRegistry::naming_profiles`](crate::stages::StageRegistry::naming_profiles)).
    /// Over any other catalog the validator refuses `override: allowed`.
    ///
    /// - Under a binding that says `override: allowed`, the named profile
    ///   decides the request: as the document in force would decide it
    ///   with that binding's `profile` written as the named one. The
    ///   binding's sessions rule, the sources of its routing value, its
    ///   overload block and its shadow stay. Its canary draws no such
    ///   request.
    /// - A request over a pair's two lists, or an encode request's three,
    ///   is decided by the named profile on its prefill side and on its
    ///   decode side. So is one that names the profile of one side. An
    ///   encode request's encoders are picked by the binding's own encode
    ///   side.
    /// - Under a binding that does not say so, the name is ignored: the
    ///   request is placed as [`Self::place`] places it. `locked` is a
    ///   binding's default.
    /// - So is a request that names its binding's own profile, one whose
    ///   name is empty and one no binding takes. A pair's binding has an
    ///   own profile where both of its sides hold one. The binding's
    ///   canary draws its share of these, as of any request
    ///   [`Self::place`] places. A pair that names its binding's own
    ///   profile is placed so too, and its placement keeps the name.
    /// - Under a document a binding of which matches by a fact of the
    ///   request, the binding whose word counts is the one that takes the
    ///   request.
    ///
    /// The call reads the document in force once. The name is looked up in
    /// that document, and the request is decided under it. A document put
    /// in force behind that read decides the calls that come after.
    ///
    /// The placement names the profile that decided
    /// ([`Placement::profile`]), and so does a decision the engine kept of
    /// the request ([`Self::explained`]). A word of the request's lease
    /// reaches every stage of the document that takes it, as any
    /// request's does.
    ///
    /// A pair's placement keeps the name. Its decode decided again
    /// ([`Placement::decode_again`]) is decided by the profile of that
    /// name too, under the document in force at that call. The caller
    /// hands the name no second time. The name of the binding's own
    /// profile is kept alike: a later document may write another profile
    /// on that binding, and the decode decided again goes by the name.
    ///
    /// The named profile's document makes its own value of a list once, at
    /// its first request over the list, as a document put in force does.
    ///
    /// A shed this call answers is counted once, as [`Self::place`] counts
    /// one: by its reason and by the name the call answers it under.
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
        // A single request's list, or an encode request's encoders, and a
        // pair's two lists.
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
        let tracks_external = self.affinity.may_have_external();
        let _ext_scope = tracks_external.then(super::super::overlap::ExternalHitScope::enter);
        let document = self.in_force();
        // The call answers its own refusals from here, and counts the shed
        // of each where it is made: three arms, each a refusal's own.
        let named = self.named_under(&document, request, profile);
        let (named, held) = named.inspect_err(|unplaced| self.count_unplaced(unplaced))?;
        let (decides, kept) = match named {
            // No binding takes the request, or its binding is locked: the
            // document read above decides it, by the road [`Self::place`]
            // takes under that document. A second read could find another
            // document in force, whose binding names another profile.
            None => (&*document, None),
            // The binding's own profile: the document read above decides
            // it too. A pair's placement keeps the name all the same: a
            // document put in force behind this call may write another
            // profile on that binding, and the pair's later decision goes
            // by the name. A name with no number is kept nowhere: that
            // decision then goes by the document in force at its call.
            Some((None, number)) => (&*document, number.filter(|_| pair.is_some())),
            Some((Some(named), number)) => {
                // A pair's later decision goes by the name its placement
                // keeps, so a pair whose name has no number is declined.
                // No later decision of a single request reads the name.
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
        // What the document that decides has a single request over a list
        // asked first is its own word, and the road reads it there. A
        // request whose binding was found by its estimated uncached tokens
        // is placed by the count that lookup took.
        let own = self.under(decides);
        let placed = match held {
            None => placed_under(own, request),
            Some(held) => placed_by_count(own, request, held),
        };
        // One match takes the placement out, as the `?` it stands for did.
        // The call's answer is final on its other arm, where a shed is
        // counted by what it states: a request that is placed runs none of
        // that arm.
        let mut placement = match placed {
            Ok(placement) => placement,
            Err(unplaced) => {
                self.count_unplaced(&unplaced);
                return Err(unplaced);
            }
        };
        if tracks_external && !placement.owes_external() {
            attach_external_hit(self, &mut placement);
        }
        placement.named = kept;
        Ok(placement)
    }

    /// What decides `request`, which names `profile`, under `document`:
    /// the document held for the name, beside the name's number
    /// ([`InForce::named`]). The name of the binding's own profile answers
    /// its number and no document: `document` itself decides. `None` where
    /// `document` decides and the name counts for nothing: no binding
    /// takes the request, or its binding is locked. The binding whose word
    /// counts is the one that takes the request ([`Self::naming_binding`]).
    /// Beside it stands the count that binding's lookup took for the
    /// request's estimated uncached tokens, where it took one.
    ///
    /// # Errors
    ///
    /// The request's decline under [`PROFILE_OVERRIDE`], where its binding
    /// says `override: allowed` and cannot take the name. What the lookup
    /// of the request's binding was refused for, under the engine's catch.
    #[inline]
    pub(super) fn named_under<'d>(
        &'static self,
        document: &'d InForce,
        request: &PlaceRequest<'_>,
        profile: &[u8],
    ) -> Result<(Option<Nameable<'d>>, Option<u16>), Unplaced> {
        let (binding, held) = self.naming_binding(document, request)?;
        match binding.map(|binding| document.named(binding, profile)) {
            Some(Ok(named)) => Ok((named, held)),
            Some(Err(_)) => Err(declined(PROFILE_OVERRIDE)),
            None => Ok((None, held)),
        }
    }

    /// The place of the binding whose word counts for a name `request`
    /// states under `document`: the one that takes the request
    /// ([`Self::named_under`]). A pair its controller placed reads its
    /// name's number under that binding too, the binding's own profile's
    /// among them ([`InForce::named`]). Where no one binding answers for the
    /// request's model, the binding is found by the request's facts
    /// ([`Self::taker_of`]). That lookup is made only under a document that
    /// matches by a fact of a request and lets one name its profile, and
    /// the count it took for the request's estimated uncached tokens
    /// stands beside the place: none where no such lookup ran.
    #[inline]
    pub(super) fn naming_binding(
        &'static self,
        document: &InForce,
        request: &PlaceRequest<'_>,
    ) -> Result<(Option<u32>, Option<u16>), Unplaced> {
        let engine = document.spec.engine();
        match engine.binding_position(request.model, request.phase()) {
            None if engine.names_any() && engine.matches_requests() => {
                self.taker_of(document, request)
            }
            found => Ok((found, None)),
        }
    }

    /// Reads each of `lists` under `document`, the one in force, ahead of
    /// a decision under a document it holds for a name. So the value a
    /// list's cell took first stays the document in force's, where
    /// [`Self::place`] finds it at one compare. The fill of a list's cell
    /// stands under the engine's catch, as a decision's does.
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

    /// The place of the binding that takes `request` under `document`, by
    /// what a binding's match reads of the request
    /// ([`Engine::binding_position_of`]). It is the lookup of a request
    /// whose model's first binding asks a fact of it. Those facts are
    /// stated as the request's making states them (`Made::matched`), under
    /// the engine's catch: the view's headers are read off the request
    /// here. No request is made for the lookup.
    ///
    /// The request's decision finds its binding again, under the document
    /// held for the name. The two findings agree: the two documents differ
    /// in that one binding's profile alone. A binding's match reads the
    /// prompt's size, the tenant, the band and a header of the view, none
    /// of which a profile makes.
    ///
    /// A match by the request's estimated uncached tokens reads more: the
    /// model's index, which moves between two lookups, by a depth of
    /// hashes that is each document's own. So the count this lookup took
    /// for the estimate is answered beside the place, and the request's
    /// placing states it and takes none ([`placed_by_count`]): one
    /// estimate a call. None where the lookup took none: under a document
    /// that matches by no estimate, and for a request estimated whole. A
    /// request that carries its binding's number is asked no list, and
    /// its count is zero (`Made::held_blocks`): the binding that its whole
    /// prompt finds is the one whose word counts for its name.
    ///
    /// [`Engine::binding_position_of`]: crate::engine::framework::Engine::binding_position_of
    #[cold]
    #[inline(never)]
    fn taker_of(
        &'static self,
        document: &InForce,
        request: &PlaceRequest<'_>,
    ) -> Result<(Option<u32>, Option<u16>), Unplaced> {
        let maker = Made::new(self, request, &[]);
        let found = self.taker_by(document, &maker).map_err(Unplaced::Refused)?;
        let held = maker.hashes.get().and_then(PromptHashes::held_blocks);
        Ok((found, held))
    }

    /// [`Self::taker_of`] for a call that holds its request's maker: the
    /// facts are stated off `maker`, under the engine's catch. A pair's
    /// decode decided again finds its request's binding so
    /// (`Self::decode_named`), as the pair's first call found it.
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

/// [`placed_under`] for a request whose binding the lookup of its name
/// found by the request's estimated uncached tokens
/// ([`InProcess::taker_of`]): `held` is the count that lookup took. The
/// placing reads `own`, which may be the document held for the name, and
/// would estimate the request a second time: later, and by that
/// document's own depth of hashes. Two estimates could find two bindings.
///
/// So the call's one value of the prompt's hashes is made here, as the
/// estimate itself makes it under `own` ([`Made::estimated`]), and keeps
/// `held`. Every statement of the call then reads that count and asks no
/// list ([`Made::held_blocks`]): the facts stated with no request made,
/// the making, a later ask, a ticket's issue and a pair's guard.
///
/// A pair is asked its decision over its two lists, as [`placed_under`]
/// asks every pair, and an encode request over its three
/// ([`encode::three_in`]). A single request is asked its decision over its
/// one list ([`single`]), whatever `own` asks a single request first. That
/// word is of the places a pick, a draw or a key's word decides ahead of a
/// request's making, and it is the document's, of its single places alone:
/// a document of pairs says it of none. No such ask answers this request.
/// No one binding takes its model's every request, so its model names no
/// place, and each of those asks hands such a request on to its decision.
///
/// A request that carries a number under its binding's target source
/// ([`target::number`](super::target::number)) is [`placed_under`]'s,
/// which reads a named worker first. The lookup of its name took no
/// estimate of it, and no statement of its call takes one
/// (`Made::held_blocks`): `held` is zero. A request over no list is
/// [`placed_under`]'s too: no estimate is taken of it.
///
/// Under a document that states a tenant's highest band the call goes on
/// with the request's copy in its cut band, as [`placed_under`]'s does
/// (`Loaded::cut_copy`): this road hands a request over its lists to
/// its decision by itself. The copy keeps `held`.
///
/// Out of line and cold: a request that names no profile, and one whose
/// binding no estimate found, run none of it.
///
/// [`single`]: fn@single
#[cold]
#[inline(never)]
fn placed_by_count<'a>(
    own: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    held: u16,
) -> Result<Placement<'a>, Unplaced> {
    if own.cuts_bands() && !request.band_cut {
        return placed_by_count(own, &own.cut_copy(request, true), held);
    }
    let spec = &own.document.spec;
    let listed = !matches!(request.lists, WorkerLists::None);
    let numbered = || super::target::number(own, request).map(|named| named.is_some());
    if !listed || (spec.names_target() && numbered().map_err(Unplaced::Refused)?) {
        return placed_under(own, request);
    }
    let mut call = Call::default();
    let kept = own.caught(|| {
        let maker = Made::asked(own, request, &call);
        maker.hashes_of_call(spec, false).keep_held_blocks(held);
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
