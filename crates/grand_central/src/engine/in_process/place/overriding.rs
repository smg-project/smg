//! A request that names its profile: under a binding that says
//! `override: allowed`, the profile the request names decides it in place
//! of the binding's own ([`InProcess::place_overriding`]).
//!
//! The engine holds, for each such binding and each profile the binding
//! could name, the document in force with that binding's `profile` written
//! as that profile ([`InForce::named`]). The request is placed under that
//! document by the road [`InProcess::place`] takes, behind what that
//! document has a single request asked first, its own word. So every step
//! of its decision reads one profile, and its facts are made by the named
//! profile's word. Its sessions rule, the sources of its routing value,
//! its overload block and its shadow are the binding's. The binding's
//! canary is left out of that document: the named profile decides every
//! request that names it.
//!
//! Those documents share the stage objects and the session table of the
//! document in force. A profile decides with what its stages hold, whichever
//! request names it, and a key keeps its pins under either.
//!
//! One name speaks for both sides of a pair: the document held for it
//! writes the name on the binding's prefill side and on its decode side.
//! A request that names the profile of one side is decided by that profile
//! on both, and no request names one side alone. The encode side of `epd`
//! stays the binding's: the name says nothing of a request's items.
//!
//! A pair is decided more than once, so its placement keeps the name, by
//! the name's number in the process. A decode decided again
//! ([`Placement::decode_again`]) is decided under the document that the
//! one in force at that call holds for the name. The name of the binding's
//! own profile is kept too: a document put in force between the two calls
//! may write another profile on that binding, and a controller decides a
//! pair's decode call by the name too (`InProcess::place_asked_overriding`).
//!
//! [`InForce::named`]: crate::engine::in_process::document::InForce::named

use super::{declined, placed_under, Made, PlaceRequest, Unplaced};
use crate::{
    engine::{
        decision::PROFILE_OVERRIDE,
        decision_engine::DecisionRefused,
        in_process::{
            document::{InForce, Nameable},
            lists::LentList,
        },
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
    ///   decode side: as the document in force would decide it with both
    ///   sides of the binding written as the named one. So is one that
    ///   names the profile of one side. An encode request's encoders are
    ///   picked by the binding's own encode side.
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
    ///   request: the first in the document's order that names its model
    ///   and its phase and whose every field holds for it. Where no one
    ///   binding answers for the request's model, the call finds that
    ///   binding ahead of the decision, by what a match reads of the
    ///   request: no request is made for it. It looks only under a
    ///   document a binding of which says the word: under any other the
    ///   name is ignored.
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
    /// name too, under the document in force at that call, and the caller
    /// hands the name no second time. The name of the binding's own
    /// profile is kept alike: behind a document that writes another
    /// profile on that binding, the decode decided again goes by the
    /// profile the pair named. A controller decides a pair's decode call
    /// so, by the name the call states again
    /// (`InProcess::place_asked_overriding`).
    ///
    /// A list has a value under each document that reads it. This call
    /// reads each list under the document in force first, so that
    /// document's value stays the first in the list's cell, where
    /// [`Self::place`] finds it at one compare. A pair's decode decided
    /// again does the same over the two lists its caller hands that call.
    /// The named profile's document makes its own value once, at its
    /// first request over the list, as a document put in force does.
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
    /// left for: its placement keeps the name by that number, and the
    /// process numbers 65,535 distinct names a request may name. A pair
    /// that names its binding's own profile is placed there all the same,
    /// and keeps no name.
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
        let document = self.in_force();
        let named = self.named_under(&document, request, profile)?;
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
                    return Err(declined(PROFILE_OVERRIDE));
                }
                let sides = pair.map(|pair| [pair.prefill, pair.decode]);
                let lists = one.into_iter().chain(sides.into_iter().flatten());
                let read = self.in_force_first(&document, lists);
                read.map_err(Unplaced::Refused)?;
                (named, number)
            }
        };
        // What the document that decides has a single request over a list
        // asked first is its own word, and the road reads it there.
        let mut placement = placed_under(self.under(decides), request)?;
        placement.named = kept;
        Ok(placement)
    }

    /// What decides `request`, which names `profile`, under `document`:
    /// the document held for the name beside the name's number, and no
    /// document beside the number for the name of the binding's own
    /// profile, which `document` itself decides ([`InForce::named`]).
    /// `None` where `document` decides and the name counts for nothing: no
    /// binding takes the request, or its binding is locked. The binding
    /// whose word counts is the one that takes the request. No one binding
    /// answers for a model whose first binding asks a fact of the request:
    /// the request's own is then found by the request ([`Self::taker_of`]).
    /// It is looked up under a document a binding of which says the word.
    /// Under any other the name is ignored, whichever binding takes the
    /// request.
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
    ) -> Result<Option<Nameable<'d>>, Unplaced> {
        let binding = self.naming_binding(document, request)?;
        match binding.map(|binding| document.named(binding, profile)) {
            Some(Ok(named)) => Ok(named),
            Some(Err(_)) => Err(declined(PROFILE_OVERRIDE)),
            None => Ok(None),
        }
    }

    /// The place of the binding whose word counts for a name `request`
    /// states under `document`: the one that takes the request
    /// ([`Self::named_under`]). A pair its controller placed reads its
    /// name's number under that binding too, the binding's own profile's
    /// among them ([`InForce::named`]).
    #[inline]
    pub(super) fn naming_binding(
        &'static self,
        document: &InForce,
        request: &PlaceRequest<'_>,
    ) -> Result<Option<u32>, Unplaced> {
        let engine = document.spec.engine();
        match engine.binding_position(request.model, request.phase()) {
            None if engine.names_any() && engine.matches_requests() => {
                self.taker_of(document, request)
            }
            found => Ok(found),
        }
    }

    /// Reads each of `lists` under `document`, the one in force, ahead of
    /// a decision under a document it holds for a name. So the value a
    /// list's cell took first stays the document in force's, where
    /// [`Self::place`] finds it at one compare, whichever call of a named
    /// request is the first to ask a list: its first, or a pair's decode
    /// decided again over lists no call has read. The fill of a list's
    /// cell stands under the engine's catch, as a decision's does.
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
    /// ([`Engine::binding_position_of`]): the lookup of a request whose
    /// model's first binding asks a fact of it. Those facts are stated as
    /// the request's making states them (`Made::matched`), under the
    /// engine's catch: the view's headers are read off the request here.
    /// No request is made for the lookup.
    ///
    /// The request's decision finds its binding again, under the document
    /// held for the name. The two findings agree: the two documents differ
    /// in that one binding's profile alone, and a binding's match reads the
    /// prompt's size, the tenant, the band and a header of the view, none
    /// of which a profile makes.
    ///
    /// [`Engine::binding_position_of`]: crate::engine::framework::Engine::binding_position_of
    #[cold]
    #[inline(never)]
    fn taker_of(
        &'static self,
        document: &InForce,
        request: &PlaceRequest<'_>,
    ) -> Result<Option<u32>, Unplaced> {
        let maker = Made::new(self, request, &[]);
        let found = self.taker_by(document, &maker);
        found.map_err(Unplaced::Refused)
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
