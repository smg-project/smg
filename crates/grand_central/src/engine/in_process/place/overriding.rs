//! A request that names its profile: under a binding that says
//! `override: allowed`, the profile the request names decides it in place
//! of the binding's own ([`InProcess::place_overriding`]).
//!
//! The engine holds, for each such binding and each profile the binding
//! could name, the document in force with that binding's `profile` written
//! as that profile ([`InForce::named`]). The request is placed under that
//! document by a single request's own road ([`super::single`]), behind
//! what that document has such a request asked first ([`SingleFirst`]). So
//! every step of its decision reads one profile, and its facts are made by
//! the named profile's word. Its sessions rule, the sources of its routing
//! value, its overload block and its shadow are the binding's. The
//! binding's canary is left out of that document: the named profile
//! decides every request that names it.
//!
//! Those documents share the stage objects and the session table of the
//! document in force. A profile decides with what its stages hold, whichever
//! request names it, and a key keeps its pins under either.
//!
//! The name is a single request's. A pair's binding holds a profile a
//! side, which one name does not say, so the validator refuses the word
//! there. A request over a pair's lists or an encode request's is placed
//! as [`InProcess::place`] places it.
//!
//! [`InForce::named`]: crate::engine::in_process::document::InForce::named

use super::{declined, place_ahead, single, target, Call, PlaceRequest, SingleFirst, Unplaced};
use crate::{
    engine::{decision::PROFILE_OVERRIDE, InProcess, WorkerLists},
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
    /// - Under a binding that does not say so, the name is ignored: the
    ///   request is placed as [`Self::place`] places it. `locked` is a
    ///   binding's default.
    /// - So is a request that names its binding's own profile, one whose
    ///   name is empty and one no binding takes. So is one over a pair's
    ///   two lists or an encode request's three. The binding's canary
    ///   draws its share of these, as of any request [`Self::place`]
    ///   places.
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
    /// A list has a value under each document that reads it. This call
    /// reads the list under the document in force first, so that
    /// document's value stays the first in the list's cell, where
    /// [`Self::place`] finds it at one compare. The named profile's
    /// document makes its own value once, at its first request over the
    /// list, as a document put in force does.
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
    /// written so. The request takes the profile it names or none.
    pub fn place_overriding<'a>(
        &'static self,
        request: &PlaceRequest<'a>,
        profile: &[u8],
    ) -> Result<Placement<'a>, Unplaced> {
        let list = match request.lists {
            WorkerLists::Single(list) => Some(list),
            WorkerLists::None => None,
            WorkerLists::Pair(_) | WorkerLists::Encode(_) => return self.place(request),
        };
        if profile.is_empty() || request.encode.is_some() {
            return self.place(request);
        }
        let document = self.in_force();
        let engine = document.spec.engine();
        let binding = engine.binding_position(request.model, request.phase());
        let named = match binding.map(|binding| document.named(binding, profile)) {
            Some(Ok(named)) => named,
            Some(Err(_)) => return Err(declined(PROFILE_OVERRIDE)),
            None => None,
        };
        // The fill of a list's cell stands under the engine's catch, as a
        // decision's does.
        if let (Some(_), Some(list)) = (named, list) {
            let in_force = self.under(&document);
            let read = self.caught(|| {
                in_force.members_of(list);
                Ok(())
            });
            read.map_err(Unplaced::Refused)?;
        }
        // No binding takes the request, its binding is locked, or it names
        // the binding's own profile: the document read above decides it, by
        // the road [`Self::place`] takes under that document. A second read
        // could find another document in force, whose binding names another
        // profile.
        let decides = named.unwrap_or(&document);
        let own = self.under(decides);
        // What the document that decides has a single request over a list
        // asked first, its own word: a named profile's document says it of
        // its own places.
        match (list, decides.single_first) {
            (Some(list), SingleFirst::Target) => target::single(own, request, list),
            (Some(list), SingleFirst::Place) => place_ahead(own, request, list),
            (list, _) => single(own, request, list, &mut Call::default()),
        }
    }
}
