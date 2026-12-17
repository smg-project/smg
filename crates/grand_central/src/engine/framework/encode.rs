//! The encode side of a pair decision under the `epd` plan: a request with encode items gets its
//! pair and each item's encoder over one view, so no item is placed on an encoder its pair's
//! prefill takes nothing from.
//!
//! The host states the encode class of every encoder and every prefill
//! ([`EncodeClasses`](crate::engine::EncodeClasses)). The pair ([`Engine::decide_pair`]) is picked
//! among the prefills whose class holds an open encoder that takes the request's media; each item
//! is placed over the encoders of the chosen prefill's class. A refusal's name comes from
//! membership, since only the registered encoders prove a gap no retry closes; the pick comes from
//! what is open. A request without items reads no encoder, and where it also asks no images of
//! its decode it reads no membership.
//!
//! An encoder takes a request by its media, by its wire (one the request's host states; any, where
//! the host states none) and by the encode side's hard demand ([`Constraints::demands`] against
//! [`EncodePool::demands`]): the demand's runtime with the wire, its references and their pipeline
//! with the items' references, its vision with the request's pixels, and no window. The pair's two
//! sides are held to no wire here.
//!
//! A request held to places of a list ([`Constraints::places`]) takes a worker at one of them, on
//! each of the three lists. An encoder outside the encoders' places is not open to the request but
//! is a member all the same: a gap is named by what the model takes.
//!
//! A class that takes a prepared input spreads several items over its light encoders ([`light`]),
//! and under a profile that places a key by its text places one under a load bound
//! ([`under_the_bound`]); no field of a policy spec turns either.

use std::ops::Range;

use super::{
    carries_a_column, column_fits, debug_assert_cells, debug_assert_indexed,
    encode_classes::{number, DecodeClasses, EncoderClasses, EncoderFacts},
    reason_of, run_profile, shed, undecided, written, AllVetoed, Buffers, Engine, Filter as _,
    PairPools, PairSide, Plan, Profile, Scratch, Set, ShedOver, UNWRITTEN_ROOM,
};
use crate::{
    engine::{
        decision::{
            Decision, LiftedVeto, Pick, ShedReason, Target, Trace, AFFINITY_COLUMN, BINDING,
            DECODE_VISION, EC_COMPATIBLE, ENCODERS, ENCODE_COLUMN, ENCODE_MEDIA, ENCODE_SCOPE,
            ENCODE_VISION, PLACES, TARGET_WORKER,
        },
        demands::{DemandFacts, Demands, References, UnmetDemand},
        sticky_sessions::{SessionTable, SessionVerdict},
        view::{
            AffinityFacts, Candidate, Constraints, Identity, Phase, PoolFacts, RequestFacts,
            WireModes, WorkerId,
        },
    },
    load::signals::{SignalCell, SignalCells},
    policies::consistent_hashing::{Head, LentRing},
    stages::filters::{HasCapacity, NotOverloaded, SessionHitFilters},
    store::EncodeHandoff,
    Draw,
};

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/encode/tests/mod.rs"]
mod tests;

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
    /// What each encoder states for hard demands, in order; empty: none states any. Another length
    /// declines a request with items whose demand names a runtime or references (`encode-column`).
    pub demands: &'a [DemandFacts],
    /// Each encoder's limit of running requests as its registration states it, by its place
    /// (`u32::MAX`: none stated); `None` limits none. Asked of a prepared input's offered encoders.
    pub(crate) limit: Option<&'a dyn Fn(usize) -> u32>,
}

/// The encode items of a request and what it asks for them.
///
/// A key that carries its text is placed on the ring lent for the items ([`Self::ring`]) where the
/// encode profile places a routing value by its text (the text's own position) or under the prefix
/// form (the text as the request's one head); any other profile asks the ring nothing. It goes to
/// the first offered encoder the ring's walk reaches, else by the ring stage's rule for such a
/// place. A key with no text, or whose lender places no head, is placed by its fingerprint, as
/// with no ring. The one call for a request overwrites `ring` with the ring that request states.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct EncodeItems<'a> {
    /// Each item's key, the caller's content hash; empty for a request without items. A key with
    /// its text ([`Identity::plain`]) is placed by that text on a ring lent for the items.
    pub keys: &'a [Identity<'a>],
    /// The caller's opaque digest over all items, placed in their stead under a class that pushes
    /// (so callers sharing a fleet agree); `None` when each item is encoded on its own.
    pub one: Option<Identity<'a>>,
    /// The items are references an encoder processes itself.
    pub references: bool,
    /// The decode of the pair must take images.
    pub decode_images: bool,
    /// The caller's hash ring of the model's workers ([`LentRing`], as [`RequestFacts::ring`]),
    /// lent so one content keeps the encoder that ring gives it, whatever its routing value.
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
    /// The rows' signal cells, in the rows' order. Where the pool handed none they are an earlier
    /// admission's, which this admission neither pays for nor lends.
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
    admitted: &'a mut Admitted,
    /// The constraints of the run the rows are lent to, as the admission
    /// was handed them.
    cx: &'a Constraints<'a>,
    /// Whether the pool handed cells: this admission copied them.
    copied: bool,
    /// Whether this admission numbered the mask anew.
    numbered: bool,
}

impl<'a> Lent<'a> {
    /// Splits the admitted buffer into its mutable rows, read-only affinity/cells/origin slices,
    /// and renumbered constraints so each encode item can stamp and clear its own `session_hit`.
    #[inline(always)]
    #[expect(
        clippy::type_complexity,
        reason = "disjoint field borrows of Admitted for the encode item loop"
    )]
    fn parts(
        self,
    ) -> (
        &'a mut [Candidate],
        &'a [AffinityFacts],
        Option<&'a SignalCells>,
        &'a [u32],
        Option<Constraints<'a>>,
    ) {
        let numbered = self.numbered.then(|| Constraints {
            stalled: &self.admitted.masked,
            held: &self.admitted.held,
            ..*self.cx
        });
        (
            &mut self.admitted.rows,
            &self.admitted.affinity,
            self.copied.then_some(&self.admitted.cells),
            &self.admitted.from,
            numbered,
        )
    }
}

impl Admitted {
    /// Admits `kept` (rows of a pool, each with its index there) in place of the admission before,
    /// with each row's affinity entry and, where the pool handed any, its cells, and lends them in
    /// the pool's stead. Under a mask of `cx` the mask is numbered anew by the rows admitted
    /// ([`Self::renumber`]), unless they are the whole pool: those stand as the host numbered them.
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

    /// The pool's index of the row at `position` here.
    #[inline(always)]
    fn origin_of(from: &[u32], position: u32) -> u32 {
        from.get(position as usize).copied().unwrap_or(position)
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.from.clear();
        self.affinity.clear();
        self.masked.clear();
    }

    /// Copies the admitted rows' cells from the pool's into the rows' order here: a stage reads a
    /// row by its index here, so on the host's cells (by pool position) it would read another row's
    /// value. A row outside the host's cells takes cells of no value. The room is kept.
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

    /// Numbers a mask over the pool's rows (`stalled`) and its held rows (`held`, rows of the
    /// mask) by the rows admitted, each by its index here: a masked row left out masks none. Mask
    /// and rows both ascend by the pool's index. The held list reserves one place a row admitted,
    /// so the first decision under a hold sizes it and no fuller hold over as many rows grows it.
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
    /// The places of the prefills the encode side admits, when it does not admit all: their rows
    /// in the host's list, ascending ([`admitted_places`]).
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
    /// Whether the pass held each side (prefill, decode) to the places above when deciding its
    /// pair; `None` where it answered ahead of its pair (`Scratch::beside_encode_pair`).
    pair_under: Option<[bool; 2]>,
}

#[cfg(feature = "in-process")]
impl Scratch {
    /// Asks `ask` right behind an encode request's pass, with the constraints the pass decided its
    /// pair under and this scratch as the pair's decision left it, as the pair's side shadows need.
    /// `cx` and `decode_cx` are the two the pass was handed; a side the pass held to places of its
    /// own (the prefills of a class with an open encoder, the decodes that take images) is stated
    /// those places.
    ///
    /// `None`, with nothing asked, where the pass answered ahead of its pair (a decline or a gap).
    /// It reads the last pass on this scratch, so a caller asks right behind its own pass only.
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

/// Writes into `places` (its room kept) the rows of a side's list that `admits` takes, among the
/// places its host states (`stated`) where it states any, ascending. `None` where the host states
/// places, one names a row of the list (of `whole` rows; the first place is the least), the pass
/// admits a row, and none admitted stands at a place. Places naming no row: the pair's to answer.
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

/// Holds the places a decode's number counts
/// ([`Scratch::hold_counted_to_vision`]) to the decodes that take images,
/// as [`admitted_places`] holds the side's own.
///
/// Cold and out of line: only a request that names its decode by a number
/// under a binding that lists labels states such places, and the pass
/// stays laid out as it was for every other request.
#[cold]
#[inline(never)]
pub(super) fn hold_to_vision(counted: &mut Vec<u32>, decodes: &[Candidate]) {
    counted.retain(|&at| decodes.get(at as usize).is_some_and(|row| row.vision));
}

/// What a request wants of an encoder, one value for every test of the pass: its media, its wire,
/// and its part of the encode side's hard demand ([`Constraints::demands`]).
///
/// The parts stand apart so the gap's name can lift one at a time ([`encode_gap`]): references
/// ([`Self::references`]), vision ([`Self::vision`]) and wire ([`Self::on_wire`]). A demand adds to
/// each: its runtime to the wire, its references and their pipeline to the items' references, and
/// its vision to the request's pixels (one test of the encoder's vision bit).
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
    /// Whether the demand names a runtime or references ([`reads_entries`]); one that names
    /// neither reads no entry of `stated`.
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

    /// Whether the encoder takes the request (references, vision, wire): the one test of an
    /// encoder, so one it refuses is left out of every pass. It must answer as
    /// [`Self::references`], [`Self::vision`] and [`Self::on_wire`] together, written out so a
    /// request with no demand reads no entry: a change to one part is made here too.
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

/// The gap's name when no encoder is open, from membership: `encoders` where `any_member` (a
/// registered encoder that states an end takes the request). Else it lifts one thing at a time:
/// vision (an encoder that states an end would take it but for its images), the role (a pushing
/// encoder takes the media, whatever its wire), the media (the request names some, none takes it).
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
    // A pushing encoder that takes the media and is not counted above lacks its role: it states
    // no end, or states one and is off the request's wire. This test reads no wire, so no runtime.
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

/// The stage that left no encoder open, where it is the overload veto's. The encoders that take
/// the request (at its places, if held to some: [`reached`]) meet the profile's hard filters in
/// order; the stage that refuses the last of them left none. A stage ahead of the veto that leaves
/// none is no saturation, nor is one behind it that refuses an encoder the veto kept. Where
/// `has-capacity` left none, it is the veto's if lifting overload opens an encoder.
/// Cold: a request an encoder is open for never comes here.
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
    let taken = || {
        reached(encode, cx.places)
            .filter(|(at, row, of)| of.class != 0 && wanted.takes(*at, row, **of))
            .map(|(_, row, _)| row)
    };
    let last = taken()
        .filter_map(|row| hard().position(|f| !f.keep(facts, row, cx)))
        .max()?;
    let stage = hard().nth(last)?.name();
    if reason_of(stage) == ShedReason::Saturated {
        return Some(stage);
    }
    let lifted = Constraints {
        overload_lifted: true,
        ..*cx
    };
    let opens = || taken().any(|row| hard().all(|f| f.keep(facts, row, &lifted)));
    (stage == HasCapacity.name() && opens()).then(|| NotOverloaded.name())
}

/// The factor of the load bound over the encoders' mean load, as a
/// fraction: five fourths ([`under_the_bound`]).
const BOUND_FACTOR: (u64, u64) = (5, 4);

/// The load bound of a prepared input: writes into `places`, ascending, which of `rows` (encoders
/// with their index among those offered) a key may take. The ceiling is 1 while their requests in
/// flight sum under their number `n`, else five fourths of the sum plus one, over `n`, rounded up;
/// a row's cap is the lesser of that and its `limit`. Every row under its cap may be taken; if none
/// is, one: the least loaded, under its limit first, ties to the first from `place` modulo `n`.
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

/// The load under which an encoder takes a chunk of a spread ([`light`]).
const SPREAD_UNDER: u32 = 2;

/// Writes into `among`, ascending, the indices of `rows` (the encoders offered) a spread may take:
/// those holding fewer requests than [`SPREAD_UNDER`] and than their `limit` of running requests.
/// Out of line: a request of one item and a class of another form never come here.
#[inline(never)]
fn light(rows: &[Candidate], limit: impl Fn(usize) -> u32, among: &mut Vec<u32>) {
    among.clear();
    let takes = |(at, row): &(u32, &Candidate)| {
        row.in_flight < SPREAD_UNDER && row.in_flight < limit(*at as usize)
    };
    among.extend((0u32..).zip(rows).filter(takes).map(|(at, _)| at));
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
    /// The `epd` plan in one decision: the pair, then each encode item's encoder into `placed`,
    /// over the open encoders of the chosen prefill's class that take the media, by the binding's
    /// encode profile, or its canary's for a request the canary takes. The canary is asked of the
    /// request's own facts here and by the pair's decision, so pair and items fall on one side.
    ///
    /// The pair is [`Self::decide_pair`]'s over both lists as handed, each side held to the rows
    /// this pass admits among its host's places ([`Constraints::places`]): for a request with items
    /// the prefills of a class with an open encoder, and where it holds its decode to images
    /// ([`EncodeItems::holds_decode_to_images`]) the decodes that take them (a decode number beside
    /// places counts among those). Keys are placed as [`EncodeItems`] says; if an item turns the
    /// request away, the claims the pair's decision made for its key are taken back.
    ///
    /// # Errors
    ///
    /// Sheds of the encode side. A shed of the pair is returned as the pair gave it, and an item's
    /// answer that turns the request away is the request's.
    /// - `binding`, `affinity-column` (a pair column, or a column on the request) and
    ///   `target-worker` (a decode number beside no places) are declined before any encode stage.
    /// - `encode-column` (an encode pool column not one entry a row) and `encode-scope` (a profile
    ///   that shows its rows to a plugin) decline a request with items.
    /// - Gaps no retry closes, named by membership over every worker: `encode-vision`,
    ///   `encode-media`, and, ahead of every list's places, `ec-compatible` and `decode-vision`.
    /// - `encoders` where one is registered and none open. Where the overload veto left none, a
    ///   binding that sheds names the veto's stage as saturated; one that steers lifts the veto.
    /// - `places`: a list's places name workers and none of them takes the request, though one
    ///   outside them does.
    ///
    /// # Invariants
    ///
    /// - The pair's two sides are held to no wire and no demand here: their caller judges a demand
    ///   of them ahead of this call.
    /// - An encoder outside the encoders' places is not open to the request: it takes no key and
    ///   opens no class.
    /// - Under a binding that steers, a stage behind the lifted veto that leaves none open is
    ///   `encoders`; one encoder open under the veto keeps it standing for every other.
    /// - A chunk that is turned away drops every chunk's encoder: one encoder of all the offered
    ///   then takes the whole request, by its first item.
    /// - The encoders offered a key are numbered anew with their mask (a masked row left out masks
    ///   none); the pair's two lists are handed on as their host numbered them, each with its mask.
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

    /// [`Self::decide_encode_pair`] into `room`, written on every road, for a caller that judged a
    /// hard demand of the pair's two sides ahead of this call, each among its own places. `unmet`
    /// is the demand that left a side nobody, and that side: a request with items is then shed
    /// under its stage with no endpoint, for that side, behind the encoders' three answers (a gap
    /// of their membership, none open, a saturated fleet) and ahead of the pair's and of the
    /// encoders' `places`. With `unmet`, where a list of the pair holds no row, the request is
    /// answered as its pair alone over no candidate ([`Self::decide_over_an_empty_list`]), and
    /// `cx` and `decode_cx` are the request's own constraints, with no list's places or mask;
    /// `decode_cx` then states no number where its host stated places the demand took. A request
    /// with no item reads no encoder: its caller sheds it ahead of this call, and `unmet` is not
    /// read for it.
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
        // The prefill's lookup, by the request's own facts as the pair's below, names the plan
        // (another plan declines) and one binding for the encode profile and both sides. A canary's
        // encode profile is asked of the same facts and runs the whole pass for a request it takes.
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
        // A shed of the encode side below carries the encode profile in its trace; a column of
        // the pair's or the request's is refused, as the other two entries refuse it, under no
        // profile.
        let bare = Trace {
            profile: index,
            ..unbound
        };
        let declined = |stage| turned_away(ShedReason::PolicyDeclined, stage, bare);
        let gap = |stage| turned_away(ShedReason::NoEndpoints, stage, bare);
        // The encode pool's columns are checked for a request with items alone, and the demand
        // column only where its demand names a runtime or references.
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
        // A decode-side number beside no places is declined, as the pair's entry declines it;
        // beside places the pair's decision counts it below. Cold, so the places read stays behind
        // the number test: merged, it cost a decision with no number five or more instructions.
        if decode_cx.target_worker.is_some() {
            std::hint::cold_path();
            if decode_cx.places.is_none() {
                *room = turned_away(ShedReason::PolicyDeclined, TARGET_WORKER, unbound);
                return;
            }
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
            // No item is placed by the request's own places on a lent ring (its routing value's or
            // its heads'): a key's run below is stated the key's own place on the items' ring, and
            // the passes over the encoders ahead of it read no ring.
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
        // Whether the encoders' places hold the request off every encoder that takes it; answered
        // behind the pairs' membership gaps below, which stand whatever the places are.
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
            // Held to places, the request takes no encoder outside them. Encoders there that do not
            // take it, beside a member outside that does, hold it off (said behind the pair's
            // gaps); places that name no encoder leave it none, and the gap below says so.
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
                // Where the binding (from the lookup above) sheds a pool the veto empties, the
                // encoders are a saturated fleet, and the shed says so.
                if vetoed != AllVetoed::Steer {
                    // The pair is not decided, and the decision says so to
                    // its caller.
                    scratch.shed_over = Some(ShedOver::Encoders);
                    *room = turned_away(ShedReason::Saturated, stage, bare);
                    return;
                }
                // Where it steers, the encoders are read again with the veto lifted, and each key's
                // run lifts it too; a stage behind the veto that still leaves none open is the gap.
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
            // A side the caller's demand left nobody is shed for that side under no profile,
            // behind the encoders' answers and ahead of the pair's. With a pair list empty there is
            // no pair: the answer is its pair's own over no candidate, under the request's `cx`.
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
        // The pairs by membership: any, any an encoder serves, any whose decode takes images. The
        // decodes' classes come from an index of this decision's decodes ([`DecodeClasses`]).
        let class_of = |at: usize| encode.prefill_classes.get(at).copied().unwrap_or(0);
        let (mut any_pair, mut any_served, mut any_vision) = (false, false, false);
        // A request with items whose decode is not held to images reads these only for a pair no
        // encoder serves; with every prefill's class open there is none, so that is asked ahead,
        // the two passes below walk no row, and the prefills' places below read the same answer.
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
        // No pair gap stands and the encoders' places hold the request off: shed under `places`,
        // naming the encoders ([`Scratch::shed_over`]). A side held off below is `places` too; the
        // decodes name themselves, the prefills nothing (no call reads it behind that refusal).
        if held_off {
            scratch.shed_over = Some(ShedOver::Encoders);
            *room = gap(PLACES);
            return;
        }
        let vision = items.decode_images || (items.references && pixels && any_vision);
        // Both lists go to the pair's decision whole, by the host's numbering, each side held to
        // the rows this pass admits among its host's places ([`admitted_places`]). A side whose
        // places name rows but none admitted is held off every worker that takes the request.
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
                // The decision says the decodes: a call that lent it the
                // decodes its request's number counts tells this refusal
                // from the prefills' by the word.
                scratch.shed_over = Some(ShedOver::Decodes);
                *room = gap(PLACES);
                return;
            };
            // A number that counts more places than the side may take ([`Constraints::counted`])
            // counts only the decodes this pass admits: the list is held to those that take images.
            if decode_cx.counted {
                scratch.hold_counted_to_vision(pools.decodes);
            }
            decode_held = Constraints {
                places: Some(places),
                ..*decode_cx
            };
            decode_cx = &decode_held;
        }
        // Which sides this pass held to its places, for the side shadows an entry reads behind the
        // pass ([`Scratch::beside_encode_pair`]). No line below writes the scratch the pair leaves.
        side.pair_under = Some([!every_prefill, !every_decode]);
        // The pair's decision is written into the caller's room and its pick read there; the room
        // holds the pass's answer from here on, but for a key that is turned away below.
        self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, room);
        let Decision::Pick(pick) = room else {
            return;
        };
        if !needs {
            return;
        }
        // The encoders' overload lift marks a pick the pair left unmarked. A pair placed by its
        // liveness lift keeps that mark, as the pair's own overload lift keeps it.
        if key_cx.overload_lifted
            && !encode_cx.overload_lifted
            && pick.trace.lifted == LiftedVeto::None
        {
            pick.trace.lifted = LiftedVeto::Overload;
        }
        // The alternates of a pair keep its prefill, so the first target's
        // class is every target's.
        let chosen = pick.targets.first().map(|target| target.position as usize);
        let class = chosen.map_or(0, class_of);
        // The chosen class's opened encoders are offered to each key, whose constraints state no
        // place: the encoders offered stand at the request's places already. One class, one form.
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
        let (offered_rows, offered_affinity, offered_cells, offered_from, offered_numbered) =
            side.offered.admit(kept, handed, key_cx).parts();
        debug_assert!(
            key_cx.places.is_none(),
            "a key's constraints state no place"
        );
        let offered_lists;
        let mut encode_cx = key_cx;
        if let Some(numbered) = offered_numbered {
            offered_lists = numbered;
            encode_cx = &offered_lists;
        }
        let one = items.one.filter(|_| form == EncodeHandoff::Push);
        placed.one = one.is_some();
        let keys = one.as_ref().map_or(items.keys, std::slice::from_ref);
        let prepared = form == EncodeHandoff::PreparedInput;
        // What the items' ring is asked for a key's text, by this encode profile. `None` with no
        // ring lent or under a profile that places by neither: the lender is then asked nothing.
        let lent = items.ring.and_then(|ring| {
            let profile = (Some(usize::from(index)), None);
            let asked = if self.key_place_of(profile) {
                Asked::Text
            } else {
                self.head_rule_of(profile).map(|_| Asked::Head)?
            };
            Some((ring, asked))
        });
        // Under a prepared input a profile placing a key by its text holds it to the encoders under
        // the load bound; any other runs over all offered. Under such a profile no host fills its
        // rows without reading worker objects ([`Engine::rows_stand_under`]), so counts are theirs.
        let bounded = prepared && self.key_place_of((Some(usize::from(index)), None));
        let limit = |at: usize| {
            let stated = encode.limit?;
            Some(stated(Admitted::origin_of(offered_from, at as u32) as usize))
        };
        let reads_encode_hit =
            self.profile_may_read_session_hit(index) && !self.sessions.is_empty();
        let encode_filters = if reads_encode_hit {
            self.session_hit_filters_for_profile(index)
        } else {
            SessionHitFilters::healthy_only()
        };
        // Each key draws its own sequence, derived from the request's seed.
        let mut seeds = Draw::new(Draw::new(facts.seed).next_u64());
        // One run of all keys over the encoders offered, but several items of a prepared input
        // spread over the light encoders, a run per chunk by its first item's key. Light is read
        // off row counts under every profile: every host reads them for a request that may spread.
        let cap = |row: usize| limit(row).unwrap_or(u32::MAX);
        let spread = prepared && keys.len() > 1;
        let (mut run, mut runs) = (0, 1);
        if spread {
            light(offered_rows, cap, &mut side.among);
            // The light encoders take a chunk each, no more of them than items. One takes the whole
            // request, and with none it goes to one of all offered: either way one run, first item.
            runs = side.among.len().clamp(1, keys.len());
        }
        // One record states every key, over the encoders offered (the passes over the encoders
        // read it no more); each key writes its own key and seed there, not a whole record.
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
                // Where the key's text stands on that ring, one ask a key. A key with no text, or
                // whose lender places no head, states no place: the stage's own ring places it.
                let place = lent.and_then(|(ring, asked)| {
                    let at = asked.place(ring, key.plain?)?;
                    Some((ring, [at]))
                });
                let (ring, ring_positions): (_, &[u64]) = match &place {
                    Some((ring, at)) => (Some(*ring), at),
                    None => (None, &[]),
                };
                // Under the bound, the encoders the key may take are its run's places, whatever the
                // profile lists; its place is its lent-ring place, else its fingerprint. A chunk is
                // bounded over the light encoders left to it; with all offered admitted, no places.
                let held;
                let mut encode_cx = encode_cx;
                if bounded {
                    let at = ring_positions.first().copied().unwrap_or(key.hash);
                    let room = &mut side.bounded;
                    match among {
                        None => {
                            let every = (0..offered_rows.len() as u32).zip(&*offered_rows);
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
                let stamped = if reads_encode_hit && !key.is_none() {
                    stamp_encode_hit(
                        &self.sessions,
                        key_facts,
                        encode_cx,
                        encode_filters,
                        offered_rows,
                    )
                } else {
                    None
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
                if let Some(at) = stamped {
                    offered_rows[at].session_hit = false;
                }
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
                    // The item's answer is the request's, so the pair's claims go too. The pair's
                    // own queue keeps the prefill's claim for the pair it waits on
                    // ([`Self::decide_pair`]); an item's names no pair to wait on.
                    self.withdraw(facts, pick);
                    *room = match of_key {
                        Decision::Pick(_) => gap(ENCODERS),
                        answered => answered,
                    };
                    return;
                };
                placed.encoders.push(Target {
                    position: Admitted::origin_of(offered_from, target.position),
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
            side.among
                .retain(|&at| Some(Admitted::origin_of(offered_from, at)) != taken);
        }
    }

    /// Takes back the claims this pass's pair pick made for the request's key, each side's under
    /// its own session: the request goes to no worker of it, and a claim left standing would lead
    /// the key's next requests there. Only a claim of this decision (known by the request's
    /// instant) still unconfirmed goes; a verdict that is no claim writes nothing, so a pin the
    /// decision followed, or moved at the rule's cap, stands. Cold: the rare end of a key's run.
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

/// Stamps `session_hit = true` on the first surviving pinned encoder in `rows` for `facts`'s
/// per-item key, returning its index so the caller clears it after the item's run.
#[cold]
#[inline(never)]
fn stamp_encode_hit(
    table: &SessionTable,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    filters: SessionHitFilters,
    rows: &mut [Candidate],
) -> Option<usize> {
    let pins = table.pins_at(facts.session(), facts.now_micros);
    if pins == [WorkerId(0); 2] {
        return None;
    }
    let mut best: Option<(usize, u8)> = None;
    for pin in pins {
        if pin == WorkerId(0) {
            continue;
        }
        for (at, row) in rows.iter().enumerate() {
            if row.id != pin {
                continue;
            }
            let place = at as u32;
            if let Some(places) = cx.places {
                if places.binary_search(&place).is_err() {
                    continue;
                }
            }
            let rank = filters.rank(facts, row, place, cx);
            if rank == SessionHitFilters::BEST_RANK {
                rows[at].session_hit = true;
                return Some(at);
            }
            if best.is_none_or(|(_, best_rank)| rank > best_rank) {
                best = Some((at, rank));
            }
        }
    }
    let (at, _) = best?;
    rows[at].session_hit = true;
    Some(at)
}
