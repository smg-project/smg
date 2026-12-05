//! The encode side of a pair decision under the `epd` plan. A request that
//! carries encode items is decided once: its pair and each item's encoder
//! over one view, so no item is placed on an encoder its pair's prefill
//! takes nothing from.
//!
//! Which encoders hand to which prefill is the host's fact: it states the
//! encode class of every encoder and of every prefill, as the encode class
//! rule derives them ([`EncodeClasses`](crate::engine::EncodeClasses)), and
//! an item is placed over the encoders of the chosen prefill's class. Three
//! sentences rule the rest. The pair is picked among the prefills whose
//! class holds an open encoder that takes the request's media. A refusal's
//! name comes from membership: only the registered encoders prove a gap no
//! retry closes. The pick comes from what is open.
//!
//! The pair itself is the pair entry's ([`Engine::decide_pair`]), entered
//! unchanged over the prefills and decodes this side admits: a prefill of a
//! class with no open encoder is no candidate of the pair, and neither is a
//! decode without the vision the request asks of it. A request without
//! items reads no encoder, and where it asks no images of its decode it
//! reads no membership: it pays the pair entry's cost alone.
//!
//! An encoder takes a request by its media and by its wire. One dialed on
//! no wire the request's host states is no member of its class, as one
//! that takes none of the media is none: no item is placed on it, and a
//! prefill it alone hands to is no candidate of the pair. A host that
//! states no wire asks nothing of an encoder's. The pair's two sides are
//! held to no wire here: their host hands them on the request's wires.
//!
//! A hard demand the encode side's constraints state
//! ([`Constraints::demands`]) is kept by that one test, a part at a time,
//! against what each encoder states beside its record
//! ([`EncodePool::demands`]). Its runtime is the rest of the request's
//! wire, its references and their pipeline stand with the items'
//! references, and its vision with the request's pixels. So an encoder
//! that fails a part is no member of its class, and what a fleet lacks is
//! named in this pass's own order, whether the request states a fact as a
//! demand or as its own. An encoder is held to no window and to no way of
//! deciding a constraint: it runs neither the prompt nor the completion.
//!
//! A class that takes a prepared input places an item by the load its
//! encoders hold ([`EncodeHandoff::PreparedInput`], [`under_the_bound`]),
//! and spreads several items over its light encoders, a chunk of items
//! each ([`light`]): the law is the pass's own for that form, and no field
//! of a policy spec turns it.
//!
//! A request held to places of a list takes a worker at one of them, on
//! each of the three lists ([`Constraints::places`]). An encoder outside the
//! encoders' places is not open to the request: no item is placed on it,
//! and a prefill it alone hands to is no candidate of the pair. It is a
//! member all the same. A gap is named by what the model takes, and a
//! place says what this request may reach.

use std::ops::Range;

use super::{
    carries_a_column, column_fits, debug_assert_cells, debug_assert_indexed, reason_of,
    run_profile, shed, undecided, written, AllVetoed, Buffers, ClassBits, Engine, PairPools,
    PairSide, PairTable, Plan, Profile, Scratch, Set, ShedOver, UNWRITTEN_ROOM,
};
use crate::{
    engine::{
        decision::{
            Decision, Pick, ShedReason, Target, Trace, AFFINITY_COLUMN, BINDING, DECODE_VISION,
            EC_COMPATIBLE, ENCODERS, ENCODE_COLUMN, ENCODE_MEDIA, ENCODE_SCOPE, ENCODE_VISION,
            PLACES, TARGET_WORKER,
        },
        demands::{DemandFacts, Demands, References, UnmetDemand},
        sticky_sessions::SessionVerdict,
        view::{
            AffinityFacts, Candidate, Constraints, Identity, Phase, PoolFacts, RequestFacts,
            WireModes, WorkerId,
        },
    },
    load::signals::{SignalCell, SignalCells},
    policies::consistent_hashing::{Head, LentRing},
    store::EncodeHandoff,
    Draw,
};

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/encode/tests/mod.rs"]
mod tests;

/// What the encode side reads of one encoder beside its candidate row, as
/// its host states it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderFacts {
    /// The encoder's encode class; `0` when it states no end. Its host
    /// numbers the classes from 1 over the encoders it lends, as their
    /// first encoder stands.
    pub class: u32,
    /// The form its registration states for the handoff, with its role or
    /// without.
    pub handoff: EncodeHandoff,
    /// It processes the references of an item itself.
    pub references: bool,
}

/// The encode pool of a pair decision: the model's encoders, open or not,
/// and the columns the encode side reads, each by a row's index in its
/// pool.
#[derive(Clone, Copy, Default)]
#[non_exhaustive]
pub struct EncodePool<'a> {
    pub encoders: &'a [Candidate],
    /// One entry an encoder.
    pub facts: &'a [EncoderFacts],
    /// The encode class of each prefill of [`PairPools::prefills`]; `0` for
    /// a prefill no encoder hands to.
    pub prefill_classes: &'a [u32],
    /// The encoders' affinity facts: empty, or one entry an encoder.
    pub affinity: &'a [AffinityFacts],
    /// The encoders' signal cells: what the encode side's stages find in
    /// [`RequestFacts::signal_cells`]. `None` where they read no signal.
    pub signal_cells: Option<&'a SignalCells>,
    /// What each encoder states for a request's hard demands, one entry an
    /// encoder ([`FixedFacts::demands`](crate::engine::view::FixedFacts::demands)):
    /// read for a request whose encode side states a demand
    /// ([`Constraints::demands`]), and by no other. The column is empty or
    /// holds one entry an encoder, in the encoders' order. An empty one
    /// says that no encoder states anything, so none meets a demand for a
    /// runtime or for media by reference. A column of any other length is
    /// declined under `encode-column` for a request with items that names
    /// either: read as stating nothing past its end, it would answer a
    /// host's mistake as an encoder that lacks a fact.
    pub demands: &'a [DemandFacts],
    /// An encoder's limit of running requests as its registration states
    /// it, by the encoder's place, and `u32::MAX` for one that states none.
    /// Asked where the chosen class takes a prepared input and its profile
    /// places a key under the load bound, of the encoders offered to that
    /// key and of no other. `None` holds no encoder to a limit. The engine
    /// of a host's own process reads each off its worker object.
    pub(crate) limit: Option<&'a dyn Fn(usize) -> u32>,
}

/// The encode items of a request and what it asks for them.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct EncodeItems<'a> {
    /// Each item's key, the caller's content hash. Empty for a request
    /// without items. A key that carries its text ([`Identity::plain`]) is
    /// placed by that text on a ring lent for the items ([`Self::ring`]).
    pub keys: &'a [Identity<'a>],
    /// The items taken as one: the caller's digest over them, opaque here.
    /// A class that pushes places it in the items' stead, so callers that
    /// share a fleet agree on it. `None` when each item is encoded on its
    /// own. A lent ring places it by its text, as it places an item's key.
    pub one: Option<Identity<'a>>,
    /// The items are references an encoder processes itself.
    pub references: bool,
    /// The decode of the pair must take images.
    pub decode_images: bool,
    /// The hash ring the request's caller keeps of the model's workers,
    /// lent for the items ([`LentRing`]): the ring a request is lent
    /// ([`RequestFacts::ring`]), read here for the encoders. A key that
    /// carries its text goes to the first encoder offered to it that this
    /// ring's walk reaches from where that text stands, and a key the walk
    /// hands to no offered encoder goes by the ring stage's rule for such
    /// a place. So one content keeps the encoder the caller's own ring
    /// gives it, whatever its request's routing value is.
    ///
    /// The encode profile's word says what the ring is asked, once a key:
    /// where the text itself stands ([`LentRing::position`]) under a stage
    /// that places a routing value by its own text, and where it stands
    /// as a request's one head ([`LentRing::head_position`]) under the
    /// prefix form, where a routing value leads its request's prompt.
    /// Under any other encode profile the ring is asked nothing.
    ///
    /// A key with no text states no place, and neither does one whose
    /// lender places no head: the stage's own ring places it by its
    /// fingerprint, as with `None`. A controller lends its own lay of its
    /// gateways' ring, by the wire contract's recipe, under a profile that
    /// places a key by its own text: a frame carries the keys' text, and
    /// no ring. The one call for a request writes here the ring that
    /// request states, whatever its caller put: through that call a value
    /// stated here is not read.
    pub ring: Option<&'a dyn LentRing>,
}

/// What a ring lent for the items is asked for a key's text, by the encode
/// profile's word ([`EncodeItems::ring`]).
#[derive(Clone, Copy)]
enum Asked {
    /// Where the text itself stands: under a stage that places a routing
    /// value by its own text.
    Text,
    /// Where the text stands as a request's one head: under the prefix
    /// form, where a routing value leads its request's prompt.
    Head,
}

impl Asked {
    /// Where `text` stands on `ring`: `None` from a lender that places no
    /// head.
    fn place(self, ring: &dyn LentRing, text: &str) -> Option<u64> {
        match self {
            Self::Text => Some(ring.position(text)),
            Self::Head => ring.head_position(Head::Text(text)),
        }
    }
}

impl EncodeItems<'_> {
    /// Whether the request's decode is held to the decodes that take
    /// images: by its demand, or by references beside pixels, which hold it
    /// so where a pair has such a decode alone. `pixels` says whether the
    /// request holds an image or a video ([`MediaCounts::holds_pixels`]).
    ///
    /// [`MediaCounts::holds_pixels`]: crate::engine::view::MediaCounts::holds_pixels
    #[must_use]
    pub const fn holds_decode_to_images(&self, pixels: bool) -> bool {
        self.decode_images || (self.references && pixels)
    }

    /// Whether the encode side lays its pass for the request: it carries
    /// an item, or its decode is held to the decodes that take images
    /// ([`Self::holds_decode_to_images`]). A request the pass is not laid
    /// for is its pair's alone. The one test of it: the pass asks it, and
    /// so do the entry of a request that names its worker and a host's
    /// door.
    #[must_use]
    pub(crate) const fn lays_a_pass(&self, pixels: bool) -> bool {
        !self.keys.is_empty() || self.holds_decode_to_images(pixels)
    }
}

/// Where an encode-pair decision puts each placed key's encoder. The host
/// keeps it beside its [`Scratch`], so a decision allocates nothing after
/// the first.
#[derive(Debug, Default)]
pub struct EncodePlaced {
    encoders: Vec<Target>,
    one: bool,
}

impl EncodePlaced {
    pub fn new() -> Self {
        Self::default()
    }

    /// The encoder of each placed key, in the keys' order: one for the one
    /// key, else one an item or one a chunk of items ([`Self::runs`]). A
    /// target's position is its row in the encode pool, and 0 in an answer
    /// read from a link: a linked target names its worker and its rank,
    /// and its row stays with the controller. Empty unless the decision is
    /// a pick.
    pub fn encoders(&self) -> &[Target] {
        &self.encoders
    }

    /// Whether the one key was placed in the items' stead. The answer says
    /// it: the list's length does not, since one item reads the same either
    /// way.
    pub fn one(&self) -> bool {
        self.one
    }

    /// Each named encoder with the run of the request's items it takes, in
    /// the encoders' order. `items` is how many items the request carries.
    ///
    /// The runs are contiguous, stand in the items' order and take every
    /// item once. The one key's encoder takes every item. With one encoder
    /// an item, each takes its own. With fewer encoders than items and no
    /// one key, the answer is by chunks. It has as many runs as encoders,
    /// the longer first, and no two differ by more than one item.
    ///
    /// Empty unless the decision is a pick. For a count that is not the
    /// request's the runs are that count's: an encoder past the last item
    /// takes an empty run.
    pub fn runs(&self, items: usize) -> impl Iterator<Item = (&Target, Range<usize>)> + '_ {
        // The one key names one encoder, and one run is every item.
        let (named, chunks) = (self.encoders.iter().enumerate(), self.encoders.len());
        named.map(move |(at, encoder)| (encoder, cut_at(items, chunks, at)))
    }

    /// Empties the list and keeps its room.
    pub(crate) fn clear(&mut self) {
        self.encoders.clear();
        self.one = false;
    }

    /// The room for the encoders an answer read from a link names, with
    /// what that answer says of the one key. Its reader empties it first
    /// ([`Self::clear`]) and writes them in the keys' order, as a decision
    /// in process does.
    #[cfg(feature = "follower")]
    pub(crate) fn room(&mut self, one: bool) -> &mut Vec<Target> {
        self.one = one;
        &mut self.encoders
    }
}

/// The run of items the chunk `at` takes where `items` are cut into `runs`
/// contiguous chunks: the longer chunks first, and no two differ by more
/// than one item. A chunk past the last item is empty. The one spelling of
/// the cut: the pass keys a chunk by its run's first item, and
/// [`EncodePlaced::runs`] answers a host by the same lines.
#[inline]
fn cut_at(items: usize, runs: usize, at: usize) -> Range<usize> {
    let (base, rest) = (items / runs.max(1), items % runs.max(1));
    let start = |at: usize| at * base + at.min(rest);
    start(at)..start(at + 1)
}

/// Rows admitted from a pool, each standing at its index here, with where
/// it stood in the pool, its affinity facts and its signal cells. One
/// operation admits them ([`Self::admit`]). What it returns lends them in
/// the pool's stead ([`Lent`]), and nothing else reads them.
#[derive(Debug, Default)]
struct Admitted {
    rows: Vec<Candidate>,
    /// Each row's index in the pool it was admitted from.
    from: Vec<u32>,
    affinity: Vec<AffinityFacts>,
    /// The rows' signal cells, a row's after the row's before it. Where
    /// the pool handed none they are an earlier admission's: such an
    /// admission pays nothing for them, and lends none.
    cells: SignalCells,
    /// The rows here that a mask over the pool names, by their index here.
    masked: Vec<u32>,
    /// The rows here that the mask's held rows name, by their index here:
    /// an earlier admission's where this one numbered nothing.
    held: Vec<u32>,
}

/// A pool as its host handed it, for one admission from it: its affinity
/// column, its signal cells where it handed any, and its count of rows.
#[derive(Clone, Copy)]
struct Handed<'a> {
    affinity: &'a [AffinityFacts],
    cells: Option<&'a SignalCells>,
    rows: usize,
}

/// What one admission lends in its pool's stead ([`Admitted::admit`]): the
/// rows admitted, and what this admission did for them. It borrows the rows
/// for as long as anything of them is read, so no later admission
/// overwrites what a reader still holds.
struct Lent<'a> {
    admitted: &'a Admitted,
    /// The constraints of the run the rows are lent to, as the admission
    /// was handed them.
    cx: &'a Constraints<'a>,
    /// Whether the pool handed cells: this admission copied them.
    copied: bool,
    /// Whether this admission numbered the mask anew.
    numbered: bool,
}

impl<'a> Lent<'a> {
    /// What stands in the pool's stead, together: the rows admitted, each
    /// at its index here, their entries of the pool's affinity column, and
    /// their signal cells where this admission copied any. One call hands
    /// all three, so no reader pairs one list's rows with another's column.
    #[inline(always)]
    fn stand_in(
        &self,
    ) -> (
        &'a [Candidate],
        &'a [AffinityFacts],
        Option<&'a SignalCells>,
    ) {
        (
            &self.admitted.rows,
            &self.admitted.affinity,
            self.copied.then_some(&self.admitted.cells),
        )
    }

    /// The run's constraints over the mask and the mask's held rows as the
    /// rows admitted number them: `None` where the admission numbered
    /// nothing, and the constraints it was handed stand.
    #[inline(always)]
    fn numbered(&self) -> Option<Constraints<'a>> {
        self.numbered.then(|| self.admitted.numbered(self.cx))
    }

    /// The pool's index of the row at `position` here.
    #[inline(always)]
    fn origin(&self, position: u32) -> u32 {
        self.admitted.origin(position)
    }
}

/// One mask over a pool's rows numbered by the rows admitted from it, whose
/// places in the pool are `from`: each masked row that was admitted is
/// pushed by its index among the admitted. Both ascend by the pool's index.
#[inline(always)]
fn number(from: &[u32], mask: &[u32], numbered: &mut Vec<u32>) {
    let mut mask = mask.iter().copied().peekable();
    for (index, &from) in (0u32..).zip(from) {
        while mask.next_if(|&at| at < from).is_some() {}
        if mask.next_if_eq(&from).is_some() {
            numbered.push(index);
        }
    }
}

impl Admitted {
    /// Admits `kept`, rows of a pool each with its index there, and lends
    /// them in the pool's stead. The rows of the admission before are
    /// emptied. Each row kept is pushed with its entry of the pool's
    /// affinity column, the pool's cells are copied where it handed any,
    /// and the mask's room is taken. Under a mask of `cx`, the constraints
    /// of the run the rows are lent to, the mask is numbered anew by the
    /// rows admitted ([`Self::renumber`]), unless those are the whole pool:
    /// a whole pool's rows stand where the host numbered them.
    #[inline(always)]
    fn admit<'a, 'r>(
        &'a mut self,
        kept: impl Iterator<Item = (usize, &'r Candidate)>,
        pool: Handed<'_>,
        cx: &'a Constraints<'a>,
    ) -> Lent<'a> {
        self.clear();
        kept.for_each(|(at, row)| self.push(row, at, pool.affinity));
        if let Some(cells) = pool.cells {
            self.copy_cells(cells);
        }
        self.take_room();
        let numbered = !cx.stalled.is_empty() && self.rows.len() != pool.rows;
        if numbered {
            self.renumber(cx.stalled, cx.held);
        }
        Lent {
            admitted: self,
            cx,
            copied: pool.cells.is_some(),
            numbered,
        }
    }

    /// `cx` over the mask as the rows here number it
    /// ([`Self::renumber`]).
    #[inline(always)]
    fn numbered<'a>(&'a self, cx: &Constraints<'a>) -> Constraints<'a> {
        Constraints {
            stalled: &self.masked,
            held: &self.held,
            ..*cx
        }
    }

    /// The pool's index of the row at `position` here.
    #[inline(always)]
    fn origin(&self, position: u32) -> u32 {
        self.from
            .get(position as usize)
            .copied()
            .unwrap_or(position)
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.from.clear();
        self.affinity.clear();
        self.masked.clear();
    }

    /// Copies the admitted rows' cells from the pool's, in the rows' order
    /// here. The host's cells are by the pool's positions, and a stage
    /// reads an admitted row by its index here: left on the host's cells
    /// it would read another row's value. A row outside the host's cells
    /// takes cells of no value. The cells here keep their room from
    /// admission to admission.
    fn copy_cells(&mut self, cells: &SignalCells) {
        let signals = cells.signals();
        let admitted = self.cells.refill(signals);
        for &at in &self.from {
            match cells.row(at) {
                Some(row) => admitted.extend_from_slice(row),
                None => admitted.extend(std::iter::repeat_n(SignalCell::NONE, signals)),
            }
        }
    }

    /// Numbers a mask over the pool's rows by the rows admitted, each by
    /// its index here: a masked row that was left out masks none. The mask
    /// and the rows both ascend by the pool's index. The mask's held rows
    /// are rows of it, numbered the same way into a list of their own: a
    /// stage of a side reads the two as a stage of a whole pool does. The
    /// held list takes its room here, one place a row admitted: the first
    /// decision under a hold sizes it once, and no fuller hold over as many
    /// rows grows it.
    fn renumber(&mut self, stalled: &[u32], held: &[u32]) {
        number(&self.from, stalled, &mut self.masked);
        self.held.clear();
        if !held.is_empty() {
            self.held.reserve(self.rows.len());
            number(&self.from, held, &mut self.held);
        }
    }

    /// Takes the room a mask numbered anew fills at most, one place a row
    /// admitted: a decision under a mask then allocates nothing that a
    /// decision under none did not, but the held list's room, which the
    /// first decision under a hold takes ([`Admitted::renumber`]).
    fn take_room(&mut self) {
        self.masked.reserve(self.rows.len());
    }

    /// Admits the pool's row `at`; its position becomes its index here.
    fn push(&mut self, row: &Candidate, at: usize, affinity: &[AffinityFacts]) {
        self.rows.push(Candidate {
            position: self.rows.len() as u32,
            ..*row
        });
        self.from.push(at as u32);
        if let Some(facts) = affinity.get(at) {
            self.affinity.push(*facts);
        }
    }
}

/// The encode side's scratch, inside the host's [`Scratch`].
#[derive(Debug, Default)]
pub(super) struct EncodeScratch {
    /// The encode profile's runs.
    run: Buffers,
    /// The encode classes with a registered encoder that takes the request,
    /// those with an open one, and the open encoders.
    encoders: EncoderClasses,
    /// The decode classes with a registered decode, and those whose decode
    /// takes images.
    decode_classes: DecodeClasses,
    /// The places of the prefills the encode side admits, when it does not
    /// admit all: their rows in the host's list, ascending
    /// ([`admitted_places`]).
    prefill_places: Vec<u32>,
    /// The places of the decodes it admits, when it does not admit all.
    decode_places: Vec<u32>,
    /// The chosen class's open encoders that take the request's media.
    offered: Admitted,
    /// The offered encoders a key may take under the load bound of a class
    /// that takes a prepared input ([`under_the_bound`]).
    bounded: Vec<u32>,
    /// The offered encoders a spread's next chunk may take ([`light`]).
    among: Vec<u32>,
    /// Whether the pass decided its pair, and then whether it held each
    /// side to the places above: the prefill's, then the decode's. `None`
    /// from the pass's start, and behind a pass that answered ahead of its
    /// pair. An entry that asks the pair's side shadows reads it right
    /// behind the pass ([`Scratch::beside_encode_pair`]).
    pair_under: Option<[bool; 2]>,
}

#[cfg(feature = "in-process")]
impl Scratch {
    /// Asks `ask` right behind an encode request's pass, with the
    /// constraints the pass decided its pair under and this scratch as the
    /// pair's decision left it. That is what an entry needs for the pair's
    /// side shadows, which read what their live sides read. `cx` and
    /// `decode_cx` are the two the pass was handed. A side the pass held to
    /// places of its own is stated those places, which stand in the encode
    /// side's buffers: the prefills of a class with an open encoder, the
    /// decodes that take images.
    ///
    /// `None`, with nothing asked, where the pass decided no pair: it
    /// answered ahead of it, as a decline or a gap. The word is the last
    /// pass's on this scratch, so a caller asks behind its own pass and
    /// nowhere else.
    pub(crate) fn beside_encode_pair<R>(
        &mut self,
        (cx, decode_cx): (&Constraints<'_>, &Constraints<'_>),
        ask: impl FnOnce(&Constraints<'_>, &Constraints<'_>, &mut Self) -> R,
    ) -> Option<R> {
        // The buffers leave the scratch while the asking writes it, as they
        // leave it for the pass.
        let side = self.encode.take()?;
        let asked = side.pair_under.map(|[prefill, decode]| {
            let prefill_held = Constraints {
                places: Some(side.prefill_places.as_slice()),
                ..*cx
            };
            let decode_held = Constraints {
                places: Some(side.decode_places.as_slice()),
                ..*decode_cx
            };
            let cx = if prefill { &prefill_held } else { cx };
            let decode_cx = if decode { &decode_held } else { decode_cx };
            ask(cx, decode_cx, self)
        });
        self.encode = Some(side);
        asked
    }
}

/// The places of a side of the pair whose rows the pass admits in part:
/// the rows of the side's list that `admits` takes, among the places the
/// side's host states (`stated`) where it states any. They ascend, as a
/// host's places do, and are written into `places`, which keeps its room
/// from decision to decision.
///
/// `None` where the request is held off every row admitted: its host
/// states places, a place names a row of the list (of `whole` rows), the
/// pass admits a row of it, and none admitted stands at a place. Places
/// that name no row of the list leave nobody out that the pass admits:
/// they are the pair's to answer, as beside a list the pass admits whole.
/// The places ascend, so the first is the least.
fn admitted_places<'a>(
    places: &'a mut Vec<u32>,
    whole: usize,
    stated: Option<&[u32]>,
    admits: impl Fn(u32) -> bool,
) -> Option<&'a [u32]> {
    places.clear();
    // A row's place is a `u32`, and a list's count of rows need not fit
    // one: a list whose last place is the last `u32` holds one row more.
    let rows = (0..whole).map_while(|at| u32::try_from(at).ok());
    let Some(stated) = stated else {
        places.extend(rows.filter(|&at| admits(at)));
        return Some(places.as_slice());
    };
    super::places::debug_assert_ascending(stated);
    let named = stated
        .iter()
        .copied()
        .take_while(|&at| (at as usize) < whole);
    places.extend(named.filter(|&at| admits(at)));
    let names_a_row = stated.first().is_some_and(|&at| (at as usize) < whole);
    let held_off = places.is_empty() && names_a_row && rows.into_iter().any(admits);
    (!held_off).then_some(places.as_slice())
}

/// The encode classes of the encoders one decision reads: the classes with
/// a registered encoder that takes the request's media, the classes with an
/// open one, and the open encoders by their row. One pass fills it
/// ([`Self::read`]), and behind it the type only answers.
///
/// A host states each encoder's class, and no class is held to the count of
/// the rows handed: one bit a number up to that count, and a list for the
/// numbers above it. No number is dropped and no set is wider than the
/// fleet. The pass sorts both lists before it ends, so no answer reads one
/// unsorted.
#[derive(Debug, Default)]
struct EncoderClasses {
    /// The classes with an open encoder that takes the request's media: one
    /// bit a class.
    open: ClassBits,
    /// The classes with a registered encoder that takes it.
    member: ClassBits,
    /// The open classes whose number the bits do not hold, ascending.
    far_open: Vec<u32>,
    /// The same of the classes with a registered encoder.
    far_member: Vec<u32>,
    /// The open encoders that take the request's media, by their row,
    /// ascending. The pass reads an encoder's hard filters once, and the
    /// items are offered from this list.
    opened: Vec<u32>,
    /// The opened encoders at the places the request is held to, each by
    /// its index among the opened: the buffer of [`Self::hold`] alone.
    reached: Vec<u32>,
}

impl EncoderClasses {
    /// Reads `encoders`, whose facts are `facts`. An encoder that states a
    /// class and takes the request (`takes`) makes its class a member.
    /// Where its hard filters keep it (`open`), it is opened and its class
    /// is open. A request held to `places` of the encode pool keeps the
    /// opened encoders at them alone ([`Self::hold`]). The membership is
    /// read over every encoder all the same: it says what the model takes,
    /// and a place says what this request may reach.
    ///
    /// The answer is whether a registered encoder that states a class takes
    /// the request, whatever its filters and the places say.
    #[inline(always)]
    fn read(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        places: Option<&[u32]>,
        takes: impl Fn(usize, &Candidate, EncoderFacts) -> bool,
        open: impl Fn(&Candidate) -> bool,
    ) -> bool {
        let width = encoders.len() + 1;
        self.open.reset(width);
        self.member.reset(width);
        self.far_open.clear();
        self.far_member.clear();
        let mut any_member = false;
        self.opened.clear();
        for (at, (row, of)) in (0u32..).zip(encoders.iter().zip(facts)) {
            if of.class != 0 && takes(at as usize, row, *of) {
                any_member = true;
                if !self.member.insert(of.class) {
                    self.far_member.push(of.class);
                }
                if open(row) {
                    self.opened.push(at);
                    if !self.open.insert(of.class) {
                        self.far_open.push(of.class);
                    }
                }
            }
        }
        if let Some(places) = places {
            self.hold(facts, width, places);
        }
        self.far_open.sort_unstable();
        self.far_member.sort_unstable();
        any_member
    }

    /// [`Self::read`] once more, for a fleet the overload veto left no
    /// encoder open in: `open` is asked with that veto lifted. The answer
    /// is whether an encoder is open now. Cold and out of line: a request
    /// an encoder is open for under the veto never comes here.
    #[cold]
    #[inline(never)]
    fn read_lifted(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        places: Option<&[u32]>,
        takes: impl Fn(usize, &Candidate, EncoderFacts) -> bool,
        open: impl Fn(&Candidate) -> bool,
    ) -> bool {
        self.read(encoders, facts, places, takes, open);
        self.any_open()
    }

    /// Holds the opened encoders to `places`, the places of the encode pool
    /// the request's host holds it to: an encoder outside them takes no key
    /// and opens no class. The places are numbered over the opened
    /// encoders by the walk that numbers a mask ([`number`]). The open
    /// classes are then read again from the encoders kept, whose facts are
    /// `facts`, into a set `width` wide. Out of line: a request held to no
    /// place runs none of it.
    #[cold]
    #[inline(never)]
    fn hold(&mut self, facts: &[EncoderFacts], width: usize, places: &[u32]) {
        super::places::debug_assert_ascending(places);
        self.reached.clear();
        number(&self.opened, places, &mut self.reached);
        // Both lists ascend, so a kept encoder moves to a slot at or ahead
        // of its own.
        let mut kept = 0;
        for &from in &self.reached {
            self.opened[kept] = self.opened[from as usize];
            kept += 1;
        }
        self.opened.truncate(kept);
        self.open.reset(width);
        self.far_open.clear();
        for &at in &self.opened {
            let class = facts.get(at as usize).map_or(0, |of| of.class);
            if !self.open.insert(class) {
                self.far_open.push(class);
            }
        }
    }

    /// Whether an encoder is open for the request.
    #[inline(always)]
    fn any_open(&self) -> bool {
        !self.opened.is_empty()
    }

    /// Whether a registered encoder that takes the request is of `class`.
    #[inline(always)]
    fn serves(&self, class: u32) -> bool {
        holds(&self.member, &self.far_member, class)
    }

    /// The open classes, bound for a pass that asks them once a row. Read
    /// through the scratch, each row loaded the set's place and its count
    /// again.
    #[inline(always)]
    fn open(&self) -> OpenClasses<'_> {
        OpenClasses {
            words: self.open.words(),
            far: &self.far_open,
        }
    }

    /// Whether each of `classes` has an open encoder.
    #[inline(always)]
    fn every_open(&self, classes: &[u32]) -> bool {
        let open = self.open();
        classes.iter().all(|&class| open.holds(class))
    }

    /// The open encoders that take the request, by their row, ascending.
    #[inline(always)]
    fn opened(&self) -> &[u32] {
        &self.opened
    }
}

/// The open classes of one decision, bound for a pass
/// ([`EncoderClasses::open`]): the set's words and its far list.
#[derive(Clone, Copy, Debug)]
struct OpenClasses<'a> {
    words: &'a [u64],
    far: &'a [u32],
}

impl OpenClasses<'_> {
    /// Whether an open encoder is of `class`.
    #[inline(always)]
    fn holds(self, class: u32) -> bool {
        holds_in(self.words, self.far, class)
    }
}

/// The decode classes of the decodes one decision reads: the classes with a
/// registered decode, and those whose decode takes images. It is filled from
/// the decodes' rows under the pair table ([`Self::fill`]) and read by a
/// class's number ([`Self::holds`], [`Self::holds_vision`]).
///
/// The classes stand in sets of bits no wider than the fleet. Under a table
/// the width is the table's own, as the pair entry keeps it, and a number
/// above it is no class of the table. Under none a class pairs by its
/// number, whatever the number: one bit a number up to the count of the
/// decodes, and a list for the numbers above it, which a dense numbering
/// never names.
#[derive(Debug, Default)]
struct DecodeClasses {
    /// The classes with a registered decode: one bit a class.
    registered: ClassBits,
    /// The classes with a registered decode that takes images.
    vision: ClassBits,
    /// Under no table, the classes of the decodes whose number the bits do
    /// not hold, ascending.
    far: Vec<u32>,
    /// The same of the decodes that take images.
    far_vision: Vec<u32>,
}

impl DecodeClasses {
    /// Fills the index from `decodes`, the decodes a decision reads of a
    /// fleet of `fleet` decodes, under `table`, and answers it filled. A
    /// decode of no class enters none. One row's insertion records the
    /// class and whether its decode takes images. A number the bits do not
    /// hold is kept in the lists under no table, and is no class under one.
    /// Both lists are sorted before the index is read.
    #[inline(always)]
    fn fill(&mut self, decodes: &[Candidate], fleet: usize, table: &PairTable<'_>) -> &Self {
        let tabled = !table.is_empty();
        let width = if tabled { table.width() } else { fleet + 1 };
        self.registered.reset(width);
        self.vision.reset(width);
        self.far.clear();
        self.far_vision.clear();
        for row in decodes.iter().filter(|row| row.pair_class != 0) {
            if self.registered.insert(row.pair_class) {
                if row.vision {
                    self.vision.insert(row.pair_class);
                }
            } else if !tabled {
                self.far.push(row.pair_class);
                if row.vision {
                    self.far_vision.push(row.pair_class);
                }
            }
        }
        self.far.sort_unstable();
        self.far_vision.sort_unstable();
        self
    }

    /// Whether a registered decode is of `class`.
    #[inline(always)]
    fn holds(&self, class: u32) -> bool {
        holds(&self.registered, &self.far, class)
    }

    /// Whether a registered decode that takes images is of `class`.
    #[inline(always)]
    fn holds_vision(&self, class: u32) -> bool {
        holds(&self.vision, &self.far_vision, class)
    }
}

/// What a request wants of an encoder: its media, its wire, and its part
/// of a hard demand ([`Constraints::demands`] of the encode side). One
/// value for every test of the pass, so each reads one request.
///
/// The three things stand apart, as the gap's name lifts one at a time
/// ([`encode_gap`]): the references ([`Self::references`]), vision
/// ([`Self::vision`]) and the wire ([`Self::on_wire`]). A demand adds to
/// each. Its runtime is the rest of the request's wire. Its references and
/// their pipeline are asked beside the items' references. Its vision and
/// the request's pixels are one test of the encoder's vision bit.
struct Wanted<'a> {
    /// The items are references an encoder processes itself.
    references: bool,
    /// The request holds an image or a video, or demands vision.
    pixels: bool,
    /// The wires the request's host states: none asks nothing.
    wires: WireModes,
    /// The demand's runtime and its references. Its vision stands in
    /// `pixels`, and nothing else of it is an encoder's to meet.
    demands: Demands,
    /// Whether the demand names a runtime or references
    /// ([`reads_entries`]): a request that names neither reads no entry of
    /// `stated`.
    held: bool,
    /// What each encoder states for a demand, by its place
    /// ([`EncodePool::demands`]).
    stated: &'a [DemandFacts],
}

impl<'a> Wanted<'a> {
    /// What the request wants, read once: `pixels` says whether it holds
    /// an image or a video.
    fn of(
        items: &EncodeItems<'_>,
        pixels: bool,
        cx: &Constraints<'_>,
        encode: &EncodePool<'a>,
    ) -> Self {
        let demands = cx.demands;
        Self {
            references: items.references,
            pixels: pixels || demands.vision,
            wires: cx.wire_modes,
            demands,
            held: reads_entries(demands),
            stated: encode.demands,
        }
    }

    /// What the encoder at `at` states for a demand: nothing, under an
    /// empty column.
    #[inline(always)]
    fn stated_at(&self, at: usize) -> DemandFacts {
        self.stated.get(at).copied().unwrap_or_default()
    }

    /// Whether the encoder processes the request's references: the items'
    /// own, and the ones a demand names with their pipeline.
    #[inline(always)]
    fn references(&self, at: usize, of: EncoderFacts) -> bool {
        (!self.references || of.references)
            && (!self.held
                || self
                    .demands
                    .references_unmet_by(self.stated_at(at))
                    .is_none())
    }

    /// Whether the encoder takes the request's images, where it holds
    /// pixels or demands vision.
    #[inline(always)]
    fn vision(&self, row: &Candidate) -> bool {
        !self.pixels || row.vision
    }

    /// Whether the encoder is on the request's wire: dialed on a wire its
    /// host states, and on the runtime its demand names.
    #[inline(always)]
    fn on_wire(&self, at: usize, row: &Candidate) -> bool {
        dialed(self.wires, row) && (!self.held || self.demands.on_runtime(self.stated_at(at)))
    }

    /// Whether the encoder takes the request: its references, its vision
    /// and its wire. The one test of an encoder for a request, so an
    /// encoder it refuses is left out of every pass. It answers what the
    /// three parts answer together ([`Self::references`], [`Self::vision`],
    /// [`Self::on_wire`]), written out so that a request with no demand
    /// reads no entry: a change to one part is made here too. Inlined by
    /// force: each pass asks it once an encoder, and its tests cost less
    /// than a call. A request that states no demand pays one test for it,
    /// behind the others.
    #[inline(always)]
    fn takes(&self, at: usize, row: &Candidate, of: EncoderFacts) -> bool {
        (!self.references || of.references)
            && self.vision(row)
            && dialed(self.wires, row)
            && (!self.held || self.meets(at))
    }

    /// Whether the encoder meets the demand's runtime and its references.
    /// Out of line: a request that states no demand never comes here.
    #[inline(never)]
    fn meets(&self, at: usize) -> bool {
        let stated = self.stated_at(at);
        self.demands.on_runtime(stated) && self.demands.references_unmet_by(stated).is_none()
    }

    /// Whether the request names media: by its own facts, or by a demand.
    fn names_media(&self) -> bool {
        self.references || self.pixels || self.demands.references != References::None
    }
}

/// Whether a demand names a runtime or references: what the pass reads an
/// encoder's entry for ([`EncodePool::demands`]). A demand that names
/// neither reads no entry, so the column's shape is not asked for it.
#[inline(always)]
fn reads_entries(demands: Demands) -> bool {
    demands.runtime != 0 || demands.references != References::None
}

/// The name of the gap when no encoder is open for the request, read from
/// membership: `any_member` says a registered encoder takes the request and
/// states an end. Else the name lifts one thing at a time, in this order.
/// Vision: an encoder that states an end would take the request but for
/// its images, with its references and its wire as they stand. The role:
/// a pushing encoder takes the media, whatever its wire. The media: the
/// request names some and no encoder takes it.
fn encode_gap(encode: &EncodePool<'_>, wanted: &Wanted<'_>, any_member: bool) -> &'static str {
    if any_member {
        return ENCODERS;
    }
    let rows = || encode.encoders.iter().zip(encode.facts).enumerate();
    let but_vision = |(at, (row, of)): (usize, (&Candidate, &EncoderFacts))| {
        of.class != 0 && wanted.references(at, *of) && wanted.on_wire(at, row)
    };
    if wanted.pixels && rows().any(but_vision) {
        return ENCODE_VISION;
    }
    // A pushing encoder that takes the media and is not counted above lacks
    // its role: one that states no end, and one that states an end and is
    // off the request's wire. This test reads no wire, and so no runtime
    // of a demand.
    let pushes = |of: &EncoderFacts| of.handoff == EncodeHandoff::Push;
    if rows().any(|(at, (row, of))| pushes(of) && wanted.references(at, *of) && wanted.vision(row))
    {
        return EC_COMPATIBLE;
    }
    if !encode.encoders.is_empty() && wanted.names_media() {
        return ENCODE_MEDIA;
    }
    ENCODERS
}

/// Whether an encoder is dialed on a wire of `wires`, the wires a request's
/// host states: every encoder is where it states none.
#[inline(always)]
fn dialed(wires: WireModes, row: &Candidate) -> bool {
    wires.is_empty() || row.wire_modes.intersects(wires)
}

/// The encoders a request may take, each with its place and its facts:
/// every encoder of the pool, or the ones at the places its host holds it
/// to ([`Constraints::places`]). A place past the pool's end names none.
fn reached<'a>(
    encode: &EncodePool<'a>,
    places: Option<&'a [u32]>,
) -> impl Iterator<Item = (usize, &'a Candidate, &'a EncoderFacts)> {
    let (encoders, facts) = (encode.encoders, encode.facts);
    let (every, held): (u32, &[u32]) = match places {
        None => (encoders.len() as u32, &[]),
        Some(places) => (0, places),
    };
    (0..every)
        .chain(held.iter().copied())
        .filter_map(move |at| {
            let at = at as usize;
            Some((at, encoders.get(at)?, facts.get(at)?))
        })
}

/// The stage that left no encoder open, when its reason is saturation:
/// the overload veto's stage. The encoders that take the
/// request are put to the profile's hard filters in their order, as a
/// pair's side puts its rows: the stage that refuses the last of them left
/// none. A stage ahead of the veto that leaves none is no saturation, and
/// neither is one behind it that refuses an encoder the veto kept. Of a
/// request held to places they are the encoders at its places
/// ([`reached`]): one outside them is none of the request's. The entry
/// asks it where no encoder is open. Under a binding that sheds a pool the
/// veto empties the stage names the shed, and under one that steers it
/// says the veto is the one to lift.
///
/// Cold and out of line: a request an encoder is open for never comes here.
#[cold]
#[inline(never)]
fn saturation(
    profile: &Profile,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    encode: &EncodePool<'_>,
    wanted: &Wanted<'_>,
) -> Option<&'static str> {
    let hard = || profile.filters.iter().filter(|f| !f.soft());
    // Where each of them is refused, counted over the hard filters: the
    // farthest of those places is the stage that left none.
    let last = reached(encode, cx.places)
        .filter(|(at, row, of)| of.class != 0 && wanted.takes(*at, row, **of))
        .filter_map(|(_, row, _)| hard().position(|f| !f.keep(facts, row, cx)))
        .max()?;
    let stage = hard().nth(last)?.name();
    (reason_of(stage) == ShedReason::Saturated).then_some(stage)
}

/// The factor of the load bound over the encoders' mean load, as a
/// fraction: five fourths ([`under_the_bound`]).
const BOUND_FACTOR: (u64, u64) = (5, 4);

/// The load bound of a class that takes a prepared input: which of `rows`
/// a key may take, into `places`, ascending. `rows` are the encoders the
/// key is held to, each with its index among the encoders offered: every
/// one of them for one item, and for a spread's chunk the light ones no
/// earlier chunk took. The law is the pass's own for that form, and no
/// field of a policy spec turns it.
///
/// The ceiling is 1 while the rows' requests in flight sum under their
/// number. Else it is five fourths of that sum plus one, over their number,
/// rounded up. An encoder's cap is the lesser of the ceiling and its limit
/// of running requests, which `limit` answers by an encoder's index. The
/// key may take every encoder that holds fewer requests than its cap. Where
/// none does it may take one: the least loaded, one under its limit ahead
/// of one at it, and among equals the first in the rows' order from the
/// key's place, `place` modulo their number.
///
/// Out of line: a class of another form never comes here.
#[inline(never)]
fn under_the_bound<'a>(
    rows: impl ExactSizeIterator<Item = (u32, &'a Candidate)> + Clone,
    limit: impl Fn(usize) -> u32,
    place: u64,
    places: &mut Vec<u32>,
) {
    places.clear();
    let count = rows.len() as u64;
    let Some(start) = place.checked_rem(count) else {
        return;
    };
    let total: u64 = rows.clone().map(|(_, row)| u64::from(row.in_flight)).sum();
    let (over, under) = BOUND_FACTOR;
    let ceiling = if total < count {
        1
    } else {
        (total.saturating_add(1).saturating_mul(over)).div_ceil(count.saturating_mul(under))
    };
    let below = |(at, row): &(u32, &Candidate)| {
        u64::from(row.in_flight) < ceiling && row.in_flight < limit(*at as usize)
    };
    places.extend(rows.clone().filter(below).map(|(at, _)| at));
    if !places.is_empty() {
        return;
    }
    let from = rows.cycle().skip(start as usize).take(count as usize);
    let least = from.min_by_key(|(at, row)| (row.in_flight >= limit(*at as usize), row.in_flight));
    places.extend(least.map(|(at, _)| at));
}

/// The load under which an encoder takes a chunk of a spread: the items of
/// a prepared input are spread over the encoders that hold fewer requests
/// than this, and fewer than their limit ([`light`]).
const SPREAD_UNDER: u32 = 2;

/// The encoders a spread may take, of `rows`, the encoders offered: those
/// that hold fewer requests than [`SPREAD_UNDER`] and than their limit of
/// running requests, which `limit` answers by a row's index. Their indices
/// go into `among`, ascending.
///
/// Out of line: a request of one item and a class of another form never
/// come here.
#[inline(never)]
fn light(rows: &[Candidate], limit: impl Fn(usize) -> u32, among: &mut Vec<u32>) {
    among.clear();
    let takes = |(at, row): &(u32, &Candidate)| {
        row.in_flight < SPREAD_UNDER && row.in_flight < limit(*at as usize)
    };
    among.extend((0u32..).zip(rows).filter(takes).map(|(at, _)| at));
}

/// Whether a set holds `class`: by its bit, or by `far`, the ascending list
/// of the numbers the bits do not hold. The bit's read is inlined into each
/// pass; the list's stays a call.
#[inline(always)]
fn holds(classes: &ClassBits, far: &[u32], class: u32) -> bool {
    holds_in(classes.words(), far, class)
}

/// [`holds`] over a set's words, for a pass that bound them once.
#[inline(always)]
fn holds_in(words: &[u64], far: &[u32], class: u32) -> bool {
    ClassBits::has_in(words, class) || (!far.is_empty() && far_holds(far, class))
}

/// Whether `far` holds `class`. A numbering that is dense over the rows
/// handed leaves the list empty, so the read stands apart from the pass
/// over the rows.
#[cold]
#[inline(never)]
fn far_holds(far: &[u32], class: u32) -> bool {
    far.binary_search(&class).is_ok()
}

/// A shed of the encode entry. Cold and out of line: the entry declines
/// ahead of its passes, and built in place at each of its early returns a
/// shed left the passes' helpers out of line.
#[cold]
#[inline(never)]
fn turned_away(reason: ShedReason, stage: &'static str, bare: Trace) -> Decision {
    shed(reason, stage, bare)
}

impl Engine {
    /// The `epd` plan in one decision: the pair, then each encode item over
    /// the encoders of the chosen prefill's encode class.
    ///
    /// The pair is the pair entry's over both lists as their host handed
    /// them, held to the rows the encode side admits: a prefill whose class
    /// holds an open encoder that takes the request's media, and every
    /// decode, or the decodes that take images when the request asks that
    /// of its decode (and when its items are references beside an image or
    /// a video and a pair has such a decode). The rows admitted are each
    /// side's places ([`Constraints::places`]), among the places its host
    /// states. With every row of a side admitted its constraints are handed
    /// on as they are. So the pair's decision judges the lists it would
    /// judge for a pair that states those places, and asks its one question
    /// of a shed. A shed of the pair is returned as the pair gave it.
    ///
    /// Under the binding's sessions rule each side of the pair is decided
    /// by its own session, as the pair entry decides it. Where an item's
    /// answer turns the
    /// request away behind its pair, the claims that pair's decision made
    /// for the request's key are taken back, each side's under its own
    /// session: the key's next request is placed again. A pin the decision
    /// followed stands, and so does one it moved at the rule's cap.
    ///
    /// An encoder takes a request on a wire its host states
    /// ([`Constraints::wire_modes`] of `encode_cx`): one dialed on none of
    /// them is left out, as one that takes none of the media is, and a
    /// host that states no wire leaves none out. The pair's two sides are
    /// held to no wire here.
    ///
    /// An encoder is held to the hard demand `encode_cx` states
    /// ([`Constraints::demands`]) by the same one test, against what it
    /// states beside its record ([`EncodePool::demands`]): to the runtime
    /// as to a wire, to the references and their pipeline with the items'
    /// references, to vision with the request's pixels, and to no window
    /// and no way of deciding a constraint. One that fails a part is left
    /// out, and the gaps below name what the encoders lack by lifting one
    /// thing at a time, a demand's part with the request's own. The pair's
    /// two sides are held to no demand here: their caller judges them
    /// ahead of this call.
    ///
    /// Before the pair, the gaps no retry closes are named by membership:
    /// no registered encoder takes the request (`encode-vision`,
    /// `encode-media`), none hands to a prefill of a pair (`ec-compatible`),
    /// no decode of a served pair takes the images asked of it
    /// (`decode-vision`). With an encoder registered and none open the stage
    /// is `encoders`. Where the overload veto is the stage that left none
    /// open, the binding's word for a pool the veto empties answers (the
    /// document's `overload.shed_when_all_vetoed`). Under a binding that
    /// sheds the encoders are saturated: the shed names `not-overloaded`
    /// and its reason is saturation. Under one that steers the items go to
    /// those encoders: they are read once more with the veto lifted, and
    /// the encode profile places each key among them with the veto lifted
    /// in its run. A stage behind the veto that then leaves none open is
    /// `encoders`, as for encoders that are not ready. One encoder that is
    /// open under the veto keeps it standing for every other: no item is
    /// steered past an open encoder to one over its thresholds.
    ///
    /// The items are placed by the binding's encode profile over the open
    /// encoders of the chosen prefill's class that take the media, each
    /// item's key as the decision's key. Under a class that pushes, the one
    /// key is placed in the items' stead when the request carries it.
    /// A key that carries its text is stated its own place on the ring
    /// lent for the items ([`EncodeItems::ring`]), and the profile's ring
    /// stage places it where that ring's walk reaches among the encoders
    /// offered: the place its request states on a lent ring places no
    /// item. `placed` holds each placed key's encoder; a request without
    /// items reads no encoder and places none.
    ///
    /// Under a binding whose canary names a profile for the encode side,
    /// that profile stands in the binding's own for a request the canary
    /// takes: in every test of this pass that reads the encode profile,
    /// the open encoders ahead of the pair among them, and in each key's
    /// run. The canary is asked of the request's own facts, at the pass's
    /// start and again by the pair's decision. So a request falls on one
    /// side of the canary for its pair and for its items.
    ///
    /// Under a class that takes a prepared input
    /// ([`EncodeHandoff::PreparedInput`]) a profile that places a key by
    /// its text places one item under a load bound, which no field of a
    /// policy spec turns. The ceiling is 1 while the offered encoders'
    /// requests in flight sum under their number. Else it is five fourths
    /// of that sum plus one, over their number, rounded up. An encoder's
    /// cap is the lesser of the ceiling and its limit of running requests,
    /// as its host states it. The profile places the key among the
    /// encoders that hold fewer requests than their cap. Where none does,
    /// the key goes to the least loaded, one under its limit ahead of one
    /// at it. Among equals it goes to the first in the encoders' order
    /// from the key's place: the place it states on the lent ring, or its
    /// own fingerprint, modulo their number. Under any other profile the
    /// item is placed over the encoders offered, with no bound.
    ///
    /// Several items of such a class are spread over its light encoders,
    /// a chunk of items each: the offered encoders that hold fewer than
    /// two requests and fewer than their limit. Two or more of them take
    /// as many contiguous chunks as the lesser of the items and their
    /// number, the longer chunks first. A chunk is placed by its first
    /// item, as one item is, over the light encoders no earlier chunk
    /// took. One light encoder takes the whole request, and with none it
    /// goes to one encoder of all the offered: either way by the first
    /// item. A chunk that is turned away drops every chunk's encoder: one
    /// encoder of all the offered then takes the request.
    /// [`EncodePlaced::runs`] names the items each encoder takes.
    ///
    /// What this side cannot read truly is declined. A request with items
    /// names `encode-column` when a column of the encode pool is not one
    /// entry a row, and `encode-scope` under an encode profile that shows its
    /// rows to a plugin: no scope is opened over the encoders offered to a
    /// key. A pair column of another length than its pool names
    /// `affinity-column`, as the pair entry names it. So does
    /// a column on the request, or rows named on it, before a stage of the
    /// encode side is asked. A number on the decode side
    /// ([`Constraints::target_worker`]) names `target-worker`: this entry
    /// counts none. A request's one call holds an encode request to the
    /// pair it names by the places of that pair's two lists.
    ///
    /// The one list this side hands on in a pool's stead, the encoders it
    /// offers a key, is numbered anew. A mask ([`Constraints::stalled`])
    /// numbers the rows of the host's pool, so beside that list it is
    /// numbered with the rows: a masked row that was left out masks none.
    /// Each key's run is a whole pass, where a rotation is turned by the
    /// rows kept: two such lists of one size turn rotations apart, and none
    /// takes a name of its own ([`PoolFacts::reach`]). The pair's two lists
    /// are handed on as their host numbered them, each with its mask.
    ///
    /// The places a list's host holds the request to
    /// ([`Constraints::places`]) number the rows of the host's pool too:
    /// the prefills' in `cx`, the decodes' in `decode_cx` and the encoders'
    /// in `encode_cx`. A side of the pair is held to the rows this side
    /// admits among them: a place whose row is not admitted opens none. So
    /// a side with places answers as its pair does for a host that states
    /// the admitted rows at its places itself. An encoder outside the
    /// encoders' places is not open to the request: it takes no key and
    /// opens no class, and a key's run over the encoders offered reads no
    /// place. The gaps named by membership are read over every worker all
    /// the same. Where a list's places name workers and none of them takes
    /// the request, though a worker outside them does, the request is held
    /// off every worker that takes it: it is shed under the places' name
    /// (`places`), which no gap says. A gap of the pairs' membership this
    /// pass reads (`ec-compatible`, `decode-vision`) is answered ahead of
    /// every list's places: no other place closes it. What the
    /// pair's own decision answers stays behind the pass, under places as
    /// under none. Places that name no worker of a list are no such case.
    /// Such places of a side shed the request as they shed its pair alone,
    /// and such places of the encoders shed it as a pool with no open
    /// encoder does.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair entry's inputs and the encode side's"
    )]
    #[inline]
    pub fn decide_encode_pair(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        encode: EncodePool<'_>,
        items: EncodeItems<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        encode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
        placed: &mut EncodePlaced,
    ) -> Decision {
        let mut decision = undecided();
        self.decide_encode_pair_into(
            facts,
            pool,
            pools,
            encode,
            items,
            cx,
            decode_cx,
            encode_cx,
            None,
            scratch,
            placed,
            &mut decision,
        );
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// [`Self::decide_encode_pair`] into a room its caller lends, for a
    /// caller that judged a hard demand
    /// of the pair's two sides ahead of this call, each among its own
    /// places. `unmet` is the demand that left a side nobody, and that
    /// side, where one did: a request with items is shed under its stage
    /// with no endpoint, for that side, behind three answers for its
    /// encoders (a gap of their
    /// membership, none open, a saturated fleet) and ahead of the pair's.
    /// Those three stand first, whatever its pair lacks. Where a list of
    /// the pair holds no row, the request is answered there as its pair
    /// alone is, over no candidate ([`Self::decide_over_an_empty_list`]):
    /// with `unmet`, `cx` and `decode_cx` are the request's own
    /// constraints, with no list's places or mask. The
    /// encoders' `places` answer waits behind the side's stage, as it
    /// waits behind a gap of the pair's membership. A
    /// request with no item reads no encoder: its caller sheds it ahead of
    /// this call, and `unmet` is not read for it.
    ///
    /// The call writes `room` on every road, whatever it held, and the
    /// caller reads the decision where it was written. The pair's decision
    /// is made there ([`Self::decide_pair_into`]), and it stays there where
    /// every item is placed. Answered as a value, the decision was copied
    /// out of the pass and again into its caller's room.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair entry's inputs, the encode side's and the decision's room"
    )]
    pub(crate) fn decide_encode_pair_into(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        encode: EncodePool<'_>,
        items: EncodeItems<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        encode_cx: &Constraints<'_>,
        unmet: Option<(UnmetDemand, PairSide)>,
        scratch: &mut Scratch,
        placed: &mut EncodePlaced,
        room: &mut Decision,
    ) {
        placed.clear();
        // The word of the list a shed is made over is this decision's: one
        // an earlier decision left goes here ([`Scratch::shed_over`]).
        scratch.shed_over = None;
        // The encode side's buffers leave the scratch for the decision: the
        // pair entry takes the scratch whole while they hold its sides'
        // places.
        let mut side = scratch.encode.take().unwrap_or_default();
        // Its word of the pair is this decision's too: one an earlier
        // decision left goes here.
        side.pair_under = None;
        self.encode_pair(
            facts, pool, pools, encode, items, cx, decode_cx, encode_cx, unmet, scratch, &mut side,
            placed, room,
        );
        scratch.encode = Some(side);
        if room.pick().is_none() {
            placed.clear();
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the pair entry's inputs, the encode side's and the decision's room"
    )]
    fn encode_pair(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        encode: EncodePool<'_>,
        items: EncodeItems<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        encode_cx: &Constraints<'_>,
        unmet: Option<(UnmetDemand, PairSide)>,
        scratch: &mut Scratch,
        side: &mut EncodeScratch,
        placed: &mut EncodePlaced,
        room: &mut Decision,
    ) {
        let unbound = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        // The prefill's lookup names the plan: a binding of another plan
        // declines, as a pair decision under a single binding is declined.
        // The lookup is by the request's own facts where a binding asks
        // one, as the pair's is below ([`Self::decide_pair`]): one binding
        // names the encode profile and both sides of the pair. Its word
        // for a pool the overload veto empties is kept from the same
        // lookup, for the encoders below. A pass that found the binding
        // ahead of the labels' road lends it to this lookup and to the
        // pair's ([`Self::prefill_entry_of`]).
        //
        // The binding's canary may name an encode profile of its own. It
        // is asked here, of the request's own facts, as the pair's
        // decision asks it below: the pass reads the encode profile's
        // hard filters ahead of that decision. A request the canary takes
        // runs the canary's encode profile through the whole pass, and
        // every other the binding's own.
        let epd = self
            .prefill_entry_of(facts)
            .and_then(|entry| match entry.binding.plan {
                Plan::Epd { encode } => {
                    let canary = entry.canary.as_ref();
                    let taken = canary.and_then(|canary| canary.encode_of(facts));
                    Some((taken.unwrap_or(encode), entry.vetoed))
                }
                Plan::Single | Plan::PdPair => None,
            });
        let Some((index, vetoed)) = epd else {
            *room = turned_away(ShedReason::PolicyDeclined, BINDING, unbound);
            return;
        };
        let Some(profile) = self.profiles.get(usize::from(index)) else {
            *room = turned_away(ShedReason::PolicyDeclined, BINDING, unbound);
            return;
        };
        // The encode profile is resolved: a shed of the encode side below
        // is made under it, and its trace says so. A column of the pair's
        // or of the request's is refused as the other two entries refuse
        // it, ahead of every profile.
        let bare = Trace {
            profile: index,
            ..unbound
        };
        let declined = |stage| turned_away(ShedReason::PolicyDeclined, stage, bare);
        let gap = |stage| turned_away(ShedReason::NoEndpoints, stage, bare);
        // The encode pool's columns are read for a request's items alone: a
        // request with none is answered whatever its host handed in them.
        // What the encoders state for a demand is read for a demand that
        // names a runtime or references, and its shape is asked for that
        // request alone.
        let needs = !items.keys.is_empty();
        if needs
            && (encode.facts.len() != encode.encoders.len()
                || encode.prefill_classes.len() != pools.prefills.len()
                || !column_fits(encode.affinity, encode.encoders)
                || (reads_entries(encode_cx.demands)
                    && !column_fits(encode.demands, encode.encoders)))
        {
            *room = declined(ENCODE_COLUMN);
            return;
        }
        // The pair's columns are refused here, as the pair entry refuses
        // them: before a stage of the encode side is asked.
        if !column_fits(pools.prefill_affinity, pools.prefills)
            || !column_fits(pools.decode_affinity, pools.decodes)
        {
            *room = turned_away(ShedReason::PolicyDeclined, AFFINITY_COLUMN, unbound);
            return;
        }
        // A column on the request, or rows named on it, name neither pool.
        // The pair entry refuses them: here they are refused before a stage
        // of the encode side is asked.
        if carries_a_column(facts) {
            *room = turned_away(ShedReason::PolicyDeclined, AFFINITY_COLUMN, unbound);
            return;
        }
        // This entry counts no number: one on its decode side is declined.
        // A request's call holds an encode request to the pair it names by
        // places.
        if decode_cx.target_worker.is_some() {
            *room = turned_away(ShedReason::PolicyDeclined, TARGET_WORKER, unbound);
            return;
        }
        debug_assert_indexed(encode.encoders);
        debug_assert_cells(encode.signal_cells, encode.encoders);
        // Both pools' cells too, here: before a stage of the encode side is
        // asked.
        debug_assert_cells(pools.prefill_signal_cells, pools.prefills);
        debug_assert_cells(pools.decode_signal_cells, pools.decodes);
        // A profile that shows its rows to a plugin answers inside a scope
        // opened over the rows of one decision. None is opened over the
        // encoders offered to a key, so no stage of such a profile is asked.
        if needs && self.marks[usize::from(index)].scoped() {
            *room = declined(ENCODE_SCOPE);
            return;
        }
        let pixels = facts.media.holds_pixels();
        let images = items.holds_decode_to_images(pixels);
        // A request with no item that asks no images of its decode is the
        // pair's alone: the pair entry answers it over the pools as handed,
        // and no pass of the encode side is laid for it.
        if !items.lays_a_pass(pixels) {
            // Decided under the constraints as handed: no side is held.
            side.pair_under = Some([false; 2]);
            self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, room);
            return;
        }
        let mut encode_facts = RequestFacts {
            phase: Phase::Encode,
            affinity: encode.affinity,
            // The encoders' own cells: the request's would be read by
            // another pool's positions.
            signal_cells: encode.signal_cells,
            // The places stated on a lent ring are the request's routing
            // value's, or its prompt's heads': no item is placed by them.
            // A key's run is stated the key's own place, on the ring lent
            // for the items, where that run is made below. The passes
            // over the encoders ahead of it read no ring. The decode
            // side's own places are that side's alone.
            ring: None,
            ring_positions: &[],
            decode_ring_positions: None,
            // The word says how the request's own key came. An item's key
            // is its content's, whatever handed the request's: it leads
            // the item under every form of the ring.
            session_key_from_rid: false,
            ..*facts
        };
        // What the request wants of an encoder: its media, its wires and
        // its part of a hard demand, read by every test below.
        let wanted = Wanted::of(&items, pixels, encode_cx, &encode);
        // What a key's run reads of the encode side's constraints: no place,
        // where the request is held to some. The encoders offered to a key
        // stand at the request's places already.
        let unplaced;
        // The same with the overload veto lifted, for a fleet the veto left
        // no encoder open in under a binding that steers (below).
        let steered;
        let mut key_cx = encode_cx;
        // Whether the encoders' places hold the request off every encoder
        // that takes it. The word waits behind the gaps of the pairs'
        // membership below: such a gap stands whatever the places are,
        // and no other place closes it.
        let mut held_off = false;
        let open = |cx: &Constraints<'_>, row: &Candidate| {
            let hard = profile.filters.iter().filter(|f| !f.soft());
            hard.into_iter().all(|f| f.keep(&encode_facts, row, cx))
        };
        if needs {
            // The encoders' classes, read by one pass ([`EncoderClasses`]).
            let any_member = side.encoders.read(
                encode.encoders,
                encode.facts,
                encode_cx.places,
                |at, row, of| wanted.takes(at, row, of),
                |row| open(encode_cx, row),
            );
            // A request held to places of the encode pool takes no encoder
            // outside them, and the pass kept the opened encoders at them
            // alone. Encoders at the places that take no such request,
            // beside one outside them that does, hold it off every encoder
            // that takes it: the pass says so behind the pair's gaps.
            // Places that name no encoder leave the request none, and the
            // gap below says so.
            if let Some(places) = encode_cx.places {
                let mut at_places = reached(&encode, Some(places)).peekable();
                let named = at_places.peek().is_some();
                held_off = any_member
                    && named
                    && !at_places.any(|(at, row, of)| of.class != 0 && wanted.takes(at, row, *of));
                unplaced = Constraints {
                    places: None,
                    ..*encode_cx
                };
                key_cx = &unplaced;
            }
            // A request the places hold off has no open encoder at them, and
            // its answer waits: the gap of no open encoder is not its own.
            if !side.encoders.any_open() && !held_off {
                // Any stage but the overload veto's that left none open is
                // the gap of encoders that are not ready.
                let veto = saturation(profile, &encode_facts, encode_cx, &encode, &wanted);
                let Some(stage) = veto else {
                    *room = gap(encode_gap(&encode, &wanted, any_member));
                    return;
                };
                // Encoders the overload veto left none of are a saturated
                // fleet where the binding sheds a pool the veto empties, and
                // the shed says so. The word is the one the pass's lookup
                // kept: that of the binding the request takes, which names
                // the encode profile too.
                if vetoed != AllVetoed::Steer {
                    // The pair is not decided, and the decision says so to
                    // its caller.
                    scratch.shed_over = Some(ShedOver::Encoders);
                    *room = turned_away(ShedReason::Saturated, stage, bare);
                    return;
                }
                // Where it steers, the items go to those encoders: they are
                // read once more with the veto lifted, and each key's run
                // lifts it too. A stage behind the veto that then leaves
                // none open is the gap all the same.
                let lifted = Constraints {
                    overload_lifted: true,
                    ..*encode_cx
                };
                let opened = side.encoders.read_lifted(
                    encode.encoders,
                    encode.facts,
                    encode_cx.places,
                    |at, row, of| wanted.takes(at, row, of),
                    |row| open(&lifted, row),
                );
                if !opened {
                    *room = gap(encode_gap(&encode, &wanted, any_member));
                    return;
                }
                // A key's run reads no place, as above.
                steered = Constraints {
                    places: None,
                    ..lifted
                };
                key_cx = &steered;
            }
            // A side of the pair that a hard demand left nobody, as this
            // call's caller judged it: said behind the encoders' own
            // answers above and ahead of the pair's, under no profile and
            // for that side, as the judge itself says it for a request
            // with no item. One list of the pair alone is no pair,
            // whatever the demand left of the other: the answer is then
            // its pair's own over no candidate, under the request's own
            // constraints, which the caller hands for such a side.
            if let Some((demand, lacking)) = unmet {
                if pools.prefills.is_empty() || pools.decodes.is_empty() {
                    let prefills = !pools.prefills.is_empty();
                    *room = self.decide_over_an_empty_list(facts, pool, prefills, cx, scratch);
                    return;
                }
                let stage = demand.stage();
                *room = turned_away(ShedReason::NoEndpoints, stage, unbound).of_side(lacking);
                return;
            }
        }
        // What the pass over the encoders found, read below. A request with
        // no item ran no pass, and asks none of it.
        let encoders = &side.encoders;
        // The pairs by membership: one at all, one an encoder serves, and
        // one whose decode takes images. The request with no item that asks
        // none of them left by the early answer.
        //
        // The decodes' classes are read from an index of this decision's
        // decodes ([`DecodeClasses`]).
        let class_of = |at: usize| encode.prefill_classes.get(at).copied().unwrap_or(0);
        let (mut any_pair, mut any_served, mut any_vision) = (false, false, false);
        // A request with items whose decode is not held to the ones that
        // take images reads these answers for one thing: a pair that no
        // encoder serves. An open class has an encoder that serves it, so
        // with every prefill's class open there is no such pair: no answer
        // is read, and the two passes below walk no row. Such a request is
        // asked that ahead, and the prefills' places below read the same
        // word.
        let every_open = || encoders.every_open(encode.prefill_classes);
        let ahead = (needs && !images).then(&every_open);
        let (decodes, prefills): (&[Candidate], &[Candidate]) = match ahead {
            Some(true) => (&[], &[]),
            _ => (pools.decodes, pools.prefills),
        };
        let decode_classes = side
            .decode_classes
            .fill(decodes, pools.decodes.len(), &pools.table);
        // The three answers only rise: the pass ends at the prefill
        // that gives the last of them the request reads. The third is read
        // for a request whose decode is held to the ones that take images.
        for (at, row) in prefills.iter().enumerate() {
            let listed = pools.table.of(&row.pair_class);
            if listed.iter().any(|&class| decode_classes.holds(class)) {
                any_pair = true;
                if !needs || encoders.serves(class_of(at)) {
                    any_served = true;
                    if !images {
                        break;
                    }
                    if listed
                        .iter()
                        .any(|&class| decode_classes.holds_vision(class))
                    {
                        any_vision = true;
                        break;
                    }
                }
            }
        }
        if needs && any_pair && !any_served {
            *room = gap(EC_COMPATIBLE);
            return;
        }
        if items.decode_images && any_served && !any_vision {
            *room = gap(DECODE_VISION);
            return;
        }
        // No gap of the pairs' membership stands, and the encoders' places
        // hold the request off every encoder that takes it. The decision
        // says whose places they are ([`Scratch::shed_over`]): a side of
        // the pair held off below bears the same name, and says no word.
        if held_off {
            scratch.shed_over = Some(ShedOver::Encoders);
            *room = gap(PLACES);
            return;
        }
        let vision = items.decode_images || (items.references && pixels && any_vision);
        // The rows the pair is picked among. Both lists go to the pair's
        // decision whole, as the host handed them, and the workers this
        // pass admits are each side's places ([`Constraints::places`]): for
        // a request with an item the prefills of a class with an open
        // encoder, and for one held to images the decodes that take them,
        // each among the places its host states
        // ([`admitted_places`]). The pair's decision then reads every row
        // by the host's own number, judges a shed over the lists it would
        // judge for a pair that states those places, and asks its one
        // question of that shed. A side whose places name rows and none
        // that this pass admits is held off every worker that takes the
        // request, and says so.
        let every_prefill = !needs || ahead.unwrap_or_else(&every_open);
        let (mut cx, mut decode_cx) = (cx, decode_cx);
        let (prefill_held, decode_held);
        if !every_prefill {
            // The open classes are read once a row here, so they are bound
            // ahead of the pass.
            let open = encoders.open();
            let serves = |at: u32| open.holds(class_of(at as usize));
            let whole = pools.prefills.len();
            let admitted = admitted_places(&mut side.prefill_places, whole, cx.places, serves);
            let Some(places) = admitted else {
                *room = gap(PLACES);
                return;
            };
            prefill_held = Constraints {
                places: Some(places),
                ..*cx
            };
            cx = &prefill_held;
        }
        let every_decode = !vision || pools.decodes.iter().all(|row| row.vision);
        if !every_decode {
            let sees = |at: u32| pools.decodes.get(at as usize).is_some_and(|row| row.vision);
            let (whole, stated) = (pools.decodes.len(), decode_cx.places);
            let admitted = admitted_places(&mut side.decode_places, whole, stated, sees);
            let Some(places) = admitted else {
                *room = gap(PLACES);
                return;
            };
            decode_held = Constraints {
                places: Some(places),
                ..*decode_cx
            };
            decode_cx = &decode_held;
        }
        // The pair is decided under each side's places where this pass
        // held it to them: the word an entry reads behind the pass, for
        // the pair's side shadows ([`Scratch::beside_encode_pair`]). No
        // line below writes the scratch that decision leaves.
        side.pair_under = Some([!every_prefill, !every_decode]);
        // The pair's entry writes its decision into the caller's room, and
        // the pick is read there. The room holds the pass's answer from
        // here on, but for a key that is turned away below. Made in a room
        // of this pass, the decision was copied out of it.
        self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, room);
        let Decision::Pick(pick) = &*room else {
            return;
        };
        if !needs {
            return;
        }
        // The alternates of a pair keep its prefill, so the first target's
        // class is every target's.
        let chosen = pick.targets.first().map(|target| target.position as usize);
        let class = chosen.map_or(0, class_of);
        // The chosen class's opened encoders are offered to each key. A
        // key's constraints state no place: the encoders offered stand at
        // the request's places already. The encoders of one class state one
        // form.
        let mut form = EncodeHandoff::None;
        let kept = encoders.opened().iter().filter_map(|&at| {
            let at = at as usize;
            let (row, of) = (encode.encoders.get(at)?, encode.facts.get(at)?);
            (of.class == class).then(|| {
                form = of.handoff;
                (at, row)
            })
        });
        let handed = Handed {
            affinity: encode.affinity,
            cells: encode.signal_cells,
            rows: encode.encoders.len(),
        };
        let offered = side.offered.admit(kept, handed, key_cx);
        debug_assert!(
            key_cx.places.is_none(),
            "a key's constraints state no place"
        );
        let (offered_rows, offered_affinity, offered_cells) = offered.stand_in();
        let offered_lists;
        let mut encode_cx = key_cx;
        if let Some(numbered) = offered.numbered() {
            offered_lists = numbered;
            encode_cx = &offered_lists;
        }
        let one = items.one.filter(|_| form == EncodeHandoff::Push);
        placed.one = one.is_some();
        let keys = one.as_ref().map_or(items.keys, std::slice::from_ref);
        let prepared = form == EncodeHandoff::PreparedInput;
        // What the ring lent for the items is asked for a key's text, by
        // the encode profile's word: the engine's two questions of the
        // profiles a request is placed by on a lent ring, asked of this
        // profile alone. `None` with no ring lent and under a profile
        // that places by neither: the lender is then asked nothing.
        let lent = items.ring.and_then(|ring| {
            let profile = (Some(usize::from(index)), None);
            let asked = if self.key_place_of(profile) {
                Asked::Text
            } else {
                self.head_rule_of(profile).map(|_| Asked::Head)?
            };
            Some((ring, asked))
        });
        // Under a prepared input a profile that places a key by its text
        // holds the key to the encoders under the load bound. Any other
        // profile runs over the encoders offered, as for every other form.
        // A host that fills its rows with no read of a worker object never
        // does so under such a profile. It holds a scorer, and the
        // engine's word of a profile that reads no count takes one scorer
        // alone, the ring with no load bound or `bucket`, and either on
        // no encode side ([`Engine::rows_stand_under`]). So the counts
        // the bound reads are the objects' own.
        let bounded = prepared && self.key_place_of((Some(usize::from(index)), None));
        let limit = |at: usize| {
            let stated = encode.limit?;
            Some(stated(offered.origin(at as u32) as usize))
        };
        // Each key draws its own sequence, derived from the request's seed.
        let mut seeds = Draw::new(Draw::new(facts.seed).next_u64());
        // The keys are placed in runs. Every request has one run of all its
        // keys, over the encoders offered, but one: several items of a
        // prepared input are spread over the class's light encoders, a
        // chunk of items each, and a chunk is a run of its first item's
        // key. Which encoders are light is read off the rows' counts under
        // every profile, with a scorer and with none: a host that fills its
        // rows with no read of a worker object reads them for a request
        // that may be spread.
        let cap = |row: usize| limit(row).unwrap_or(u32::MAX);
        let spread = prepared && keys.len() > 1;
        let (mut run, mut runs) = (0, 1);
        if spread {
            light(offered_rows, cap, &mut side.among);
            // The light encoders take a chunk each, and no more of them
            // than the items. One takes the whole request, and with none it
            // goes to one encoder of all the offered: either way in one
            // run, by the first item.
            runs = side.among.len().clamp(1, keys.len());
        }
        // One record states every key: the encode side's facts, read no
        // more by the passes over the encoders, over the encoders offered.
        // A key writes its own key and its seed there. Made anew for each
        // key, the whole record was written once a key.
        let every_key = &mut encode_facts;
        every_key.affinity = offered_affinity;
        every_key.signal_cells = offered_cells;
        // One room for every key's decision: each key's run writes it whole.
        let mut of_key = undecided();
        'runs: loop {
            // The run's keys, and the encoders they may take where the
            // request is spread: the light ones no earlier chunk took.
            let (of_run, among) = if spread {
                let first = cut_at(keys.len(), runs, run).start;
                let Some(of_run) = keys.get(first..=first) else {
                    break;
                };
                let left = &side.among[..];
                (of_run, (!left.is_empty()).then_some(left))
            } else {
                (keys, None)
            };
            // Under a profile that reads no bound a chunk's run is held to
            // those encoders as the places of its run.
            let lit;
            let mut encode_cx = encode_cx;
            if let Some(left) = among.filter(|left| !bounded && left.len() != offered_rows.len()) {
                lit = Constraints {
                    places: Some(left),
                    ..*encode_cx
                };
                encode_cx = &lit;
            }
            for key in of_run {
                // Where the key's own text stands on that ring: one ask of
                // the lender a key, kept here for the key's run. A key with
                // no text states no place, and neither does one whose lender
                // places no head: the stage's own ring places it.
                let place = lent.and_then(|(ring, asked)| {
                    let at = asked.place(ring, key.plain?)?;
                    Some((ring, [at]))
                });
                let (ring, ring_positions): (_, &[u64]) = match &place {
                    Some((ring, at)) => (Some(*ring), at),
                    None => (None, &[]),
                };
                // The encoders the key may take under the bound, stated as the
                // places of its run: the engine's own rule for a request held
                // to a part of its list, whatever the profile lists. The key's
                // place among them is the one it states on the lent ring, and
                // its own fingerprint where it states none. With every encoder
                // under its cap the run is the one of any other form. A chunk
                // is held to the bound over the light encoders left to it.
                let held;
                let mut encode_cx = encode_cx;
                if bounded {
                    let at = ring_positions.first().copied().unwrap_or(key.hash);
                    let room = &mut side.bounded;
                    match among {
                        None => {
                            let every = (0..offered_rows.len() as u32).zip(offered_rows);
                            under_the_bound(every, cap, at, room);
                        }
                        Some(among) => {
                            let left = among.iter().map(|&at| (at, &offered_rows[at as usize]));
                            under_the_bound(left, cap, at, room);
                        }
                    }
                    if side.bounded.len() != offered_rows.len() {
                        held = Constraints {
                            places: Some(&side.bounded),
                            ..*encode_cx
                        };
                        encode_cx = &held;
                    }
                }
                // A key placed on the lent ring states its place there, which
                // stands for its own run alone: its record is its own.
                let ringed;
                let key_facts = match ring {
                    Some(_) => {
                        ringed = RequestFacts {
                            session_key: *key,
                            seed: seeds.next_u64(),
                            ring,
                            ring_positions,
                            ..*every_key
                        };
                        &ringed
                    }
                    None => {
                        every_key.session_key = *key;
                        every_key.seed = seeds.next_u64();
                        &*every_key
                    }
                };
                run_profile(
                    profile,
                    index,
                    key_facts,
                    pool,
                    Set::side(offered_rows, None, None),
                    encode_cx,
                    &mut side.run,
                    &mut of_key,
                );
                // A key's pick is read where its decision stands: its run
                // wrote it there.
                let target = match &of_key {
                    Decision::Pick(of_key) => of_key.targets.first(),
                    Decision::Shed(_) | Decision::Queue(_) => None,
                };
                let Some(target) = target else {
                    // A chunk's key that is turned away drops every chunk's
                    // encoder: one encoder of all the offered then takes the
                    // whole request, by its first item.
                    if runs > 1 {
                        placed.encoders.clear();
                        side.among.clear();
                        (run, runs) = (0, 1);
                        continue 'runs;
                    }
                    // The item's answer is the request's, and the pair goes
                    // with it: the claims its two sides made go too, at the
                    // one place this pass turns a request away behind its
                    // pair. The pair routine's own queue is its decode side's
                    // and keeps the prefill's claim for the pair it waits on
                    // ([`Self::decide_pair`]). An item's queue names no pair
                    // to wait on, so its claims are taken back as at a shed.
                    self.withdraw(facts, pick);
                    *room = match of_key {
                        Decision::Pick(_) => gap(ENCODERS),
                        answered => answered,
                    };
                    return;
                };
                placed.encoders.push(Target {
                    position: offered.origin(target.position),
                    pair: None,
                    ..*target
                });
            }
            run += 1;
            if run == runs {
                break;
            }
            // The encoder a chunk took takes no later chunk.
            let taken = placed.encoders.last().map(|encoder| encoder.position);
            side.among.retain(|&at| Some(offered.origin(at)) != taken);
        }
    }

    /// Takes back the claims a pair's pick made for the request's key, each
    /// side's under that side's own session. The pick is this pass's own
    /// ([`Self::decide_pair`]) and the pass returns without it, so the
    /// request goes to no worker of it. A claim is a pin ahead of its
    /// dispatch: left standing, it would lead the key's next requests to a
    /// pair this request never reached. The table takes back a claim this
    /// decision made where it still stands unconfirmed, as the pair's
    /// decision takes back its prefill side's where no prefill pairs. A
    /// verdict that is no claim writes nothing: a pin the decision
    /// followed stands, and so does one it moved at the rule's cap. The
    /// key's next request is then placed again.
    ///
    /// The table knows a claim of this decision by the request's instant:
    /// both sides claimed under it, each side's facts being the request's
    /// with the side's phase. A later decision's claim on the same worker
    /// is dated later and stands.
    ///
    /// Cold and out of line: an item's answer that turns its request away
    /// is the rare end of a key's run, and the keys' loop holds one call.
    #[cold]
    #[inline(never)]
    fn withdraw(&self, facts: &RequestFacts<'_>, pick: &Pick) {
        let session = |phase| RequestFacts { phase, ..*facts }.session();
        let at = facts.now_micros;
        if let SessionVerdict::Claimed(claimed) = pick.session_verdict {
            self.sessions
                .move_claim(session(Phase::Prefill), claimed, WorkerId(0), at);
        }
        let decode = pick.targets.first().and_then(|target| target.pair);
        let decode = decode.map(|pair| pair.decode_verdict.on(pair.decode_id));
        if let Some(SessionVerdict::Claimed(claimed)) = decode {
            self.sessions
                .move_claim(session(Phase::Decode), claimed, WorkerId(0), at);
        }
    }
}
