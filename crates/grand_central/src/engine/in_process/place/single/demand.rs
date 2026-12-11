//! The ask of a single request that states a hard demand ([`demanding`]).
//! A demand that every worker of the request's list meets narrows nothing
//! ([`met`]). A first attempt whose demand a worker of the list fails is
//! held to the workers that meet it ([`unmet`], [`held_to_demand`]).

use super::{ask, single};
use crate::{
    engine::{
        demands::Demands,
        framework::{AloneAsks, OwnPicker},
        in_process::{
            call::Call,
            lists::LentList,
            place::placed_under,
            request::{plain_of, PlaceRequest},
            unplaced::Unplaced,
            AloneWord, Loaded, PoolMembers,
        },
    },
    tracking::Placement,
};

/// [`not_plain`] of a request that states a hard demand.
///
/// A hard demand that every worker of the request's list meets narrows
/// nothing: the request's decision would keep every worker the demand is
/// judged of. Such a request is asked again as one that states none, where
/// that makes it plain ([`met`]). A first attempt whose demand a worker of
/// the list fails is held to the workers that meet it, where one pick
/// among them answers it ([`unmet`]). A retry is handed to its decision,
/// as it was.
///
/// Two tests here tell the three apart early. A retry is never plain
/// ([`plain_of`]), so it leaves ahead of the list's entry: a host may
/// state a retry's runtime as a demand, and a list of one runtime meets
/// that. Then the demand's runtime alone is judged of the list
/// ([`list_meets`]), the first of a request's demands
/// ([`Demands::unmet_by`]): a list of two runtimes fails it. The whole
/// demand is judged behind both ([`met`], [`held_to_demand`]), so neither
/// test decides what a request is answered.
///
/// Out of line: a request that states no demand runs none of it. The
/// whole demand is not judged here, and no demand behind the runtime is
/// judged here alone. Judged at once, the whole demand read every field
/// ahead of its first compare, in a frame of six saved registers: a
/// request whose list failed the runtime paid 54 instructions more than
/// its decision, counted with Callgrind. Judged here one demand after
/// another, the later demands were left as calls, and the frame they
/// need was built for every request: that request paid 44 more, and one
/// whose list failed the last demand 145.
///
/// [`not_plain`]: super::not_plain
#[inline(never)]
pub(super) fn demanding<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    let first = request.attempt == 0 && request.tried.is_empty();
    let runtime = Demands {
        runtime: request.demands.runtime,
        ..Demands::default()
    };
    if !first {
        return single(engine, request, list, call);
    }
    if list_meets(engine, list, runtime) {
        return met(engine, request, list, call);
    }
    unmet(engine, request, list, call)
}

/// Whether every worker of `list` meets `demands`: the runtime a request
/// states alone ([`demanding`]), or the whole of what it states ([`met`]).
/// `false` where no list is lent.
///
/// The list says so by its own entry, one judgement for the list and no
/// row read
/// ([`PoolRecords::all_meet`](crate::engine::records::PoolRecords::all_meet)).
/// The entry is read where the list's records stand
/// ([`Loaded::members_kept`]): nothing is made here, so the test refuses
/// no list lent wrong and stands under no catch.
///
/// So a request that states a demand is decided, as it was, in three
/// cases, whatever its list states. A list's first such request is, where
/// nothing made the list's records ahead of it: its decision makes them.
/// A request whose named profile brings in a document of its own is, each
/// time: a list's cell takes the value of the document in force first.
/// And so is each such request over a list that its host published ahead
/// of the document in force, until the host publishes the list again.
///
/// In its caller's own lines: it calls nothing.
#[inline(always)]
fn list_meets(engine: Loaded<'static, '_>, list: Option<LentList<'_>>, demands: Demands) -> bool {
    let records = list.and_then(|lent| engine.members_kept(lent));
    let records = records.and_then(|members| members.records.get());
    records.is_some_and(|records| records.all_meet(demands))
}

/// [`demanding`] of a first attempt whose list meets the runtime it
/// demands.
///
/// Where every worker of the list meets the whole demand ([`list_meets`])
/// and the request is plain but for it ([`plain_of`]), a copy of the
/// request with the demand cleared takes the road the document asks of a
/// plain request ([`placed_under`]), with the band that its call made of
/// it ([`placed_cut`]): it is placed where the plain request
/// is, and no decision is made for it. One whose demand a worker fails
/// goes the way of a list that fails the runtime ([`unmet`]). One that is
/// not plain for another reason too is handed to its decision, as it was.
///
/// The whole demand is judged, and not the part of it that the request's
/// role holds ([`Demands::held_by`]): a list that meets the whole meets
/// each part, and a request whose role holds less is decided, as it was.
///
/// Both tests stand ahead of the copy that is asked: a request that is
/// decided pays for none. Out of line: [`demanding`] builds no frame.
///
/// [`placed_cut`]: crate::engine::in_process::place::placed_cut
#[inline(never)]
fn met<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    let undemanding = || PlaceRequest {
        demands: Demands::default(),
        made: request.made.clone(),
        ..*request
    };
    if !list_meets(engine, list, request.demands) {
        return unmet(engine, request, list, call);
    }
    if plain_of(&undemanding(), &[], None).is_none() {
        return single(engine, request, list, call);
    }
    placed_under(engine, &undemanding())
}

/// [`demanding`] of a first attempt whose list does not meet its demand by
/// the list's entry ([`list_meets`]): a worker fails the runtime it
/// demands, or a demand judged behind the runtime ([`met`]), or the list
/// keeps no records yet.
///
/// Under a document one of whose profiles turns the crate's own rotation
/// ([`Engine::turns_a_set`]) the request is held first to the workers that
/// meet its demand, where one pick among them answers it
/// ([`held_to_demand`]). Under every other document it is handed to its
/// decision, as it was, behind one read of the build's mark.
///
/// So it is under a document that names a source of a routing value
/// ([`AppliedSpec::names_key_source`]), behind one read more: a request
/// made states its key, which its placement names, and a pick names
/// none. Such a request's placement names the value, as it did, so the
/// hold turns no answer of any document.
///
/// Where a hold may follow, the word the list keeps is read ahead of it,
/// of whatever model it is
/// ([`PoolMembers::alone_of_first`]). A word that names no
/// place the rotation picks at alone hands the request to its decision
/// here: no pick would follow a hold, and a place of another kind pays
/// these reads and no more. No name is compared for it. A gateway's list
/// is one model's, and a request of another model than the list's is
/// decided there, as it was. Where the word names such a place, and where
/// the list keeps none yet, the hold compares the name and asks what is
/// missing.
///
/// Out of line, and it builds no frame: it reads what stands and calls
/// nothing, and the call it hands the request to is its last act.
///
/// [`Engine::turns_a_set`]: crate::engine::framework::Engine::turns_a_set
/// [`AppliedSpec::names_key_source`]: super::AppliedSpec::names_key_source
#[inline(never)]
fn unmet<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    let spec = engine.document.spec.engine();
    if !spec.turns_a_set() || engine.document.spec.names_key_source() {
        return single(engine, request, list, call);
    }
    let kept = list.and_then(|lent| engine.members_kept(lent));
    if let Some(word) = kept.and_then(|members| members.alone_of_first()) {
        let follows = match word {
            Some((profile, AloneAsks::Nothing)) => {
                spec.own_picker(profile.0) == Some(OwnPicker::Turns)
            }
            _ => false,
        };
        if !follows {
            return single(engine, request, list, call);
        }
    }
    held_to_demand(engine, request, list, call)
}

/// [`unmet`] under a document one of whose profiles turns the crate's own
/// rotation: the call's first ask ([`ask`]), behind the hold of that
/// rotation to the workers that meet the request's demand.
///
/// A request's decision keeps the workers of its list that meet its hard
/// demand ahead of every stage, and is made among their places
/// ([`PoolRecords::meeting`]). Under the crate's own rotation that
/// decision takes no turn of the list: the workers it keeps take turns by
/// the rotation of their own set. One pick among the same places names
/// the same worker by the same turn, as it does for a request held to the
/// workers its route's rule takes ([`ruled`]). So the call is held here as
/// that one is held ([`hold_ahead`]): the places the demand keeps stand in
/// the call ([`Call::admitted`]) under the rotation's mark
/// ([`Call::held_by_rotation`]), and a copy of the request with the demand
/// cleared is asked. Where one kind of worker alone meets the demand, the
/// list lends the call that kind's places as it keeps them
/// ([`PoolRecords::held_to`]): the hold allocates nothing and copies no
/// place. The copy is plain but for the places
/// ([`Made::held`]): the engine's short path picks among them, and no
/// whole decision is made. Where that path names no pick, the copy is
/// decided among the places: where no worker that meets the demand is
/// eligible, where the list is dialed on no wire the request states, and
/// at each later ask of the call. No stage reads a request's demand
/// behind the door that keeps it, so that decision is the one the request
/// was asked.
///
/// No request is made for a pick, so a pick's placement names no routing
/// value. A decision's names the one its binding's sources derive, so no
/// request comes here under a document that names such a source
/// ([`unmet`]): the pick withholds no value that the decision named.
///
/// The pick is the whole answer: none is noted with a lease
/// ([`single::noted`](crate::engine::in_process::single::noted)). A first attempt is
/// held here where the call asks a place or a key first ([`not_plain`]):
/// the document of a draw names no place of the rotation. Such a document
/// keeps no sample, and takes no word on a lease beside its session
/// table's, which has none for this pick. Under a document that asks
/// more of a pick, the call asks a request that states a demand its
/// decision first, as the request states it.
///
/// The request is held where all of this is so, and is handed to its
/// decision ([`single`]) where any of it is not. Its list keeps records:
/// nothing is made here, as nothing is where the list's entry is read
/// ([`list_meets`]). Its place is one where a pick follows the hold: the
/// list's own word names the place's profile and asks nothing beside it
/// ([`AloneAsks::Nothing`], as the short path reads it), and that
/// profile's picker is the crate's own rotation ([`OwnPicker::Turns`]).
/// At a place that asks more of a request (the charge of its binding's
/// admission, its labels, a key of its sessions rule), and under any
/// other picker, the short path names no pick for a held request: every
/// ask is a whole decision, which its own door holds to the same places,
/// and no hold is opened for it. The word is read as the list keeps it
/// ([`PoolMembers::alone_kept`]): that read asks no stage
/// and fills nothing. A list that keeps no word of the request's model
/// is asked it under the engine's catch ([`word_asked`]). Most requests
/// whose place takes no pick never come here: [`unmet`] reads the list's
/// word first, with no name compared. The request is plain but for its
/// demand ([`plain_of`]). And a worker of the list fails the demand while
/// another meets it, judged as the decision judges a single request's: as
/// the request states it, of the list whole. A demand that no worker
/// meets is the decision's to refuse by its own word, as it is behind a
/// rule that takes no worker ([`taken_by_none`]).
///
/// The hold is none of the call's asks ([`ASKS`]), and its time is the
/// request's: the count of the budget starts ahead of it
/// ([`Call::begin`]), as ahead of a rule's hold.
///
/// Out of line: a request under a document with no such profile runs none
/// of it.
///
/// [`PoolRecords::meeting`]: crate::engine::records::PoolRecords::meeting
/// [`PoolRecords::held_to`]: crate::engine::records::PoolRecords::held_to
/// [`ASKS`]: crate::engine::in_process::call::ASKS
/// [`taken_by_none`]: crate::engine::in_process::place::taken_by_none
/// [`hold_ahead`]: crate::engine::in_process::place::hold_ahead
/// [`ask`]: super::ask
/// [`ruled`]: super::ruled
/// [`Made::held`]: super::Made::held
/// [`not_plain`]: super::not_plain
/// [`single`]: super::single
#[inline(never)]
fn held_to_demand<'a, 'l>(
    engine: Loaded<'static, '_>,
    request: &PlaceRequest<'a>,
    list: Option<LentList<'l>>,
    call: &mut Call<'l>,
) -> Result<Placement<'a>, Unplaced> {
    debug_assert!(call.admitted.is_none(), "a call's first ask");
    let Some(lent) = list else {
        return single(engine, request, list, call);
    };
    let Some(members) = engine.members_kept(lent) else {
        return single(engine, request, list, call);
    };
    let word = match members.alone_kept(request.model) {
        Some(word) => word,
        None => word_asked(engine, members, request.model)?,
    };
    let Some((profile, AloneAsks::Nothing)) = word else {
        return single(engine, request, list, call);
    };
    let spec = engine.document.spec.engine();
    if spec.own_picker(profile.0) != Some(OwnPicker::Turns) {
        return single(engine, request, list, call);
    }
    let undemanding = PlaceRequest {
        demands: Demands::default(),
        made: request.made.clone(),
        ..*request
    };
    let records = members.records.get();
    let (Some(records), Some(_)) = (records, plain_of(&undemanding, &[], None)) else {
        return single(engine, request, list, call);
    };
    call.begin(request);
    let (failed, places) = records.held_to(request.demands);
    let Some(places) = places.filter(|_| failed.is_some()) else {
        return single(engine, request, list, call);
    };
    call.admitted = Some(places);
    call.held_by_rotation = true;
    ask::<false, false>(engine, &undemanding, list, call)
}

/// The list's own word of the single place of `model`, asked where
/// `members` keeps no word of that model
/// ([`PoolMembers::alone`]): the list's first fill, or the
/// word of another model than the list's, which asks the document. It
/// runs under the engine's catch, as the same ask ahead of a plain
/// request's pick does ([`place_ahead`]): a fault costs its request alone.
/// The list keeps its first fill, so every later request of that model
/// reads the word where it stands.
///
/// Out of line: a gateway's list is one model's, and asks once.
///
/// [`place_ahead`]: super::place_ahead
#[cold]
#[inline(never)]
fn word_asked(
    engine: Loaded<'static, '_>,
    members: &PoolMembers,
    model: &str,
) -> Result<Option<AloneWord>, Unplaced> {
    let spec = &engine.document.spec;
    let word = engine.caught(|| Ok(members.alone(spec, model)));
    word.map_err(Unplaced::Refused)
}
