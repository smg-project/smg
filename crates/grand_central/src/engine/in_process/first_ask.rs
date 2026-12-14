//! What a document says of a single request's first ask.
//!
//! The engine's own call asks first, of a single request over a list, what
//! its document lets it answer ahead of the request's maker: a place one
//! pick decides, a draw of two rows, a key's settled pin. [`FirstAsk`] is
//! the record of the words that call tests there, and that a decision's
//! pass reads behind it. Each word is read of the document once, where the
//! record is made ([`FirstAsk::of`]), and the engine's value of the
//! document holds the record whole
//! ([`InForce::first_ask`](super::document::InForce::first_ask)).
//!
//! A new word of a first ask stands here, in this record, beside the
//! others.

use super::document::SingleFirst;
use crate::{document::spec::AppliedSpec, tracking::lease::EventSet};

/// The words a document says of a single request's first ask
/// ([`SingleFirst`]). The engine's value of the document holds them inline
/// ([`InForce::first_ask`](super::document::InForce::first_ask)): a request
/// tests each as a byte of the value its decision already reads.
#[derive(Debug)]
pub(super) struct FirstAsk {
    /// [`InForce::owes_sends_alone`](super::document::InForce::owes_sends_alone)
    /// but for the load limits of an admission
    /// ([`Engine::owes_sends_unadmitted`](crate::engine::Engine::owes_sends_unadmitted)),
    /// read once, here: a count of sends, with those load limits where a
    /// binding turns an admission on, is all that takes a word of a lease,
    /// and the document keeps no sample. The place one pick decides then
    /// holds no lease where the engine's own call asked, and its placement
    /// owes its send ([`Loaded::placed_or`](super::loaded::Loaded::placed_or)).
    /// Its binding names no
    /// admission, or one of limits alone, whose charge the pick is made
    /// behind ([`Self::notes_charged`]). Neither does a request that call
    /// decides with none made ([`super::single::issued_bare`]): no binding
    /// that names an admission has such a place. The send is counted to the
    /// load limits by its worker, as a lease's dispatch is. A request that
    /// call made keeps its lease beside an admission. Where those counts
    /// serve the load limits alone, the place one pick decides owes no send
    /// over a list that shares no worker with a pool of a load limit
    /// ([`Self::sends_serve_load_limits`]).
    pub(super) owes_sends_unadmitted: bool,
    /// Whether the document's counts of sends serve an admission's load
    /// limits alone
    /// ([`Engine::sends_serve_load_limits`](crate::engine::Engine::sends_serve_load_limits)),
    /// read once, here: no stage of a profile reads a count. The place one
    /// pick decides then owes its send only where its list names a worker
    /// that a pool of a load limit ever took
    /// ([`PoolMembers::listed`](super::PoolMembers::listed)): no load limit
    /// reads a send over any other list. Under every other document each
    /// such place owes its send, and so does a decision made with no
    /// request built under any document.
    ///
    /// A worker that enters a pool later is read without the sends such
    /// places put on it, until a report of it states them: at the first
    /// request of the pool's model that this engine decides, at a worker's
    /// new labels and at a registration. So is a stage that a later
    /// document brings and that reads a count.
    pub(super) sends_serve_load_limits: bool,
    /// Whether the draw that call asks first ([`SingleFirst::Drawn`]) is
    /// asked by the binding a request's own facts find: a binding of the
    /// document states a fact of the request in its `match`, and every
    /// single place is drawn but for its match
    /// ([`Engine::singles_drawn_by_request`](crate::engine::Engine::singles_drawn_by_request)).
    /// Read once, here. The call reads it behind a list's word that names
    /// no profile for the request's model alone: a model one binding takes
    /// whole is drawn by its list's word, as under any document that draws
    /// first. The document's view shows no header, so the facts that find
    /// a binding are a request's own, with no list of headers made. And
    /// no single decision of the document reads who holds a prompt, which
    /// a list's bare word asks of its document too: the draw names no
    /// holder.
    pub(super) drawn_by_request: bool,
    /// Whether the place that call asks first ([`SingleFirst::Place`]) is
    /// picked under the binding a request's own facts find: a binding of
    /// the document states a fact of the request in its `match`, and one
    /// pick decides every single place but for its match
    /// ([`Engine::singles_alone_by_request`](crate::engine::Engine::singles_alone_by_request)).
    /// Read once, here. The call reads it behind a list's word that names
    /// no pick: a model one binding takes whole is picked by its list's
    /// word, as under any document that asks a place first. The
    /// document's view shows no header, so the facts that find a binding
    /// are a request's own, with no list of headers made. And no binding
    /// reads a source of a routing value
    /// ([`AppliedSpec::names_key_source`]): the placement of a request
    /// made names the request's key, and a pick's names none.
    pub(super) picked_by_request: bool,
    /// Whether one pick decides a charged place of the document for a
    /// request the engine's own call states
    /// ([`single::charged`](super::single::charged)): a single place
    /// where nothing but the charge of its binding's admission stands in
    /// the way, which states a rate limit and no load limit
    /// ([`Engine::picks_charged`](crate::engine::Engine::picks_charged)),
    /// under a document that takes no word on a lease and keeps no sample
    /// ([`InForce::leases_or_samples`](super::document::InForce::leases_or_samples)),
    /// as a pick leaves no record. Read
    /// once, here: the call that asks a request's place first reads it
    /// behind a pick that named none, the decision's pass reads it for a
    /// request whose list's word names such a place, and no other request
    /// pays for it.
    pub(super) picks_charged: bool,
    /// [`Self::picks_charged`] under a document that takes a word on a
    /// lease and keeps no sample: whether one pick decides a charged place
    /// of it all the same. The pass then answers the pick as it answers a
    /// pick of no limit there: the place where the session table or a
    /// count of sends alone takes the word, and else the pick noted with
    /// its lease ([`single::noted`](super::single::noted)). Under a
    /// document that keeps a sample the charged request is made, as
    /// before. So it is where the call asks first for a place that owes
    /// its send ([`SingleFirst::Owing`]): the decision behind a list's
    /// word that names no pick asks its pass none. Read once, here: the
    /// decision's pass reads it behind [`Self::picks_charged`], for a
    /// request whose list's word names such a place, and no other request
    /// pays for it.
    ///
    /// A place whose admission states a limit of tokens is none of these
    /// places, under either word
    /// ([`Engine::picks_charged`](crate::engine::Engine::picks_charged)):
    /// the charge ahead of a pick keeps no word, and the end of such a
    /// request's lease trues it up by one. Its request is made and charged
    /// at its whole decision.
    pub(super) notes_charged: bool,
    /// Whether a labelled place of the document is charged ahead of its
    /// pick ([`Engine::charges_labelled`](crate::engine::Engine::charges_labelled)),
    /// under a document that takes no word on a lease and keeps no sample.
    /// Read once, here: the decision's pass reads it behind a labelled
    /// pick that named nobody
    /// ([`place::labelled_made`](super::place::labelled_made)).
    pub(super) charges_labelled: bool,
    /// Whether the draw that the call asks first ([`SingleFirst::Drawn`])
    /// charges a request of a place of the document ahead of it: a single
    /// place where nothing but the charge of its binding's admission
    /// stands between it and its picker's draw of two rows, which states
    /// a rate limit and no load limit
    /// ([`Engine::draws_charged`](crate::engine::Engine::draws_charged)).
    /// Read once, here: the call reads it behind a list's word that names
    /// no profile for the request's model, where a request ends at a
    /// whole decision under any other document.
    pub(super) draws_charged: bool,
    /// Whether the ask of a key that the call makes first
    /// ([`SingleFirst::Key`]) lets a request that states one follow its
    /// key's settled pin with no request made: a single place of the
    /// document is its sessions rule's by assignment for a request with no
    /// key, under a rule that holds no cap of a key's requests
    /// ([`Engine::follows_settled`](crate::engine::Engine::follows_settled)).
    /// Read once, here: the call reads it behind a short path that left a
    /// keyed request to its rule, and under any other document such a
    /// request is made at once.
    pub(super) follows_settled: bool,
}

impl FirstAsk {
    /// The words of `spec`, beside what the one call for a request asks
    /// first under it ([`SingleFirst`]). One function makes both: three of
    /// the words decide that answer, and two are read of it. The caller
    /// states what it read of the document already: the kinds the document
    /// takes beside its session table (`hears_beside_table`), whether it
    /// takes a word on a lease or keeps a sample (`leases_or_samples`),
    /// whether it keeps a sample (`samples`), and whether a count of sends
    /// is all that takes a word of a lease (`owes_sends_alone`).
    pub(super) fn of(
        spec: &AppliedSpec,
        hears_beside_table: EventSet,
        leases_or_samples: bool,
        samples: bool,
        owes_sends_alone: bool,
    ) -> (Self, SingleFirst) {
        let engine = spec.engine();
        let owes_sends_unadmitted = engine.owes_sends_unadmitted();
        let draws = owes_sends_alone && !spec.names_key_source();
        // Under a match by the request each single place is drawn for the
        // requests its binding takes. What finds a binding is stated with
        // no request made where the view shows no header. And what a
        // list's bare word asks of a model (`bare_stands`) is asked of the
        // document: no source of a routing value (`draws`), and no single
        // decision that reads who holds a prompt. A binding that says
        // `override: allowed` states every profile's needs there, a
        // profile's that no single place names too.
        //
        // Neither word holds under a match by a request's estimated
        // uncached tokens: the estimate is taken of a request's hashed
        // prompt, against the list its decision reads, and neither the
        // draw nor the pick ahead of a making hashes one. Such a
        // document's requests are made.
        let estimates = engine.matches_by_estimate();
        let drawn_by_request = draws
            && !estimates
            && engine.singles_drawn_by_request()
            && spec.view_headers().next().is_none()
            && !super::singles_read_holders(spec);
        // Under a match by the request one pick decides each single place
        // for the requests its binding takes, and the pick is the whole of
        // what the document asks of a plain request, as under a document
        // that asks a place first with no match. What finds a binding is
        // stated with no request made where the view shows no header.
        // And no binding reads a source of a routing value: a request
        // made states its key, which its placement names, and a pick
        // names none.
        let picked_by_request = !leases_or_samples
            && !estimates
            && engine.singles_alone_by_request()
            && spec.view_headers().next().is_none()
            && !spec.names_key_source();
        let single_first = if spec.names_target() {
            SingleFirst::Target
        } else if picked_by_request || (!leases_or_samples && engine.singles_alone()) {
            SingleFirst::Place
        } else if draws && (engine.singles_drawn() || drawn_by_request) {
            SingleFirst::Drawn
        } else if !samples
            && !hears_beside_table.intersects(EventSet::LEASE)
            && engine.singles_alone_unkeyed()
        {
            SingleFirst::Key
        } else if owes_sends_unadmitted && engine.singles_alone_or_made() {
            // The pick of such a place asks no key, so its placement names
            // none, ahead of the request's maker as inside a decision's
            // pass: a binding may read a source of a routing value here.
            SingleFirst::Owing
        } else {
            SingleFirst::Decision
        };
        // The call's draw asks a request's own facts ahead of a charged
        // draw, and a draw under the binding they find charges nothing.
        // So the two words never both hold: a document that draws by the
        // request names no place whose draw is charged
        // (`Engine::singles_drawn_by_request`).
        debug_assert!(
            !(drawn_by_request && engine.draws_charged()),
            "a document that draws by the request names no charged draw"
        );
        let made = Self {
            owes_sends_unadmitted,
            sends_serve_load_limits: engine.sends_serve_load_limits(),
            drawn_by_request,
            picked_by_request,
            picks_charged: !leases_or_samples && engine.picks_charged(),
            notes_charged: leases_or_samples && !samples && engine.picks_charged(),
            charges_labelled: !leases_or_samples && engine.charges_labelled(),
            draws_charged: single_first == SingleFirst::Drawn && engine.draws_charged(),
            follows_settled: single_first == SingleFirst::Key && engine.follows_settled(),
        };
        (made, single_first)
    }
}
