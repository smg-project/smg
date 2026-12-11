//! What the limits of one admission charged a request, and what the
//! request's end settles of it.
//!
//! The charge is one word ([`Charged`]), kept from the request's decision
//! to its lease's end. It says how it was made ([`Again`]), and keeps the
//! part of the body that the decision charged as cached ([`Held`]). A good
//! end trues the word's limits up by the counts it states ([`EndCounts`],
//! [`true_up`]). An end that states none keeps the charge, and moves that
//! part from the cached budget to the uncached one ([`untrued`]).

use super::{bit, Ended, Limit, Parted, KINDS, LIMITS, LIMIT_BITS};
use crate::document::spec::RateLimitBy;

/// Whether a word of a charge was made again ([`Charged::again`]), with
/// what size, and whether its end gives back: what its request's good end
/// settles ([`true_up`]). A bit each in the word's last byte, above the
/// bits of its limits ([`LIMITS`]): each test of how a word was made is
/// one test of that byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Again {
    /// The word of the decision that charged the request. It names the
    /// limits that took the request's part, so its end settles both ways:
    /// it gives back, and it takes.
    No = 0,
    /// Made again, with the size that its request states now, for a
    /// request that the limits in force charged at its first decision: a
    /// later decision of its call, and a ticket's turn under the document
    /// that issued the ticket. It names every limit of tokens that can
    /// read the request, so it cannot say what the request took of a table
    /// that has passed a tenant uncounted: such a table gives nothing back
    /// to its end ([`Tenants::true_up`]). Every other counter settles both
    /// ways.
    ///
    /// [`Tenants::true_up`]: super::Tenants::true_up
    Sized = 1 << LIMIT_BITS,
    /// Made again, with the size that its request states now, for a
    /// request whose first decision the engine cannot place under the
    /// limits in force: a retry and an ask that its host states as made
    /// again, which hand no word of that decision, and a ticket's turn
    /// behind a pushed document. A limit that began to count tokens since
    /// then never charged the request. So the word's end gives nothing
    /// back, in any counter, and takes what the request used beyond its
    /// size.
    Taking = 1 << (LIMIT_BITS + 1),
    /// Made again for a request that states no size. The word holds no
    /// prompt part, and its good end settles the output alone.
    Unsized = 1 << (LIMIT_BITS + 2),
}

/// A body's tokens, and the part of them that a decision charged as cached
/// in the sixteen bits that the word of a charge keeps for it
/// ([`Charged`]).
///
/// The part is exact where the body states under 65,536 tokens. A longer
/// body's part is rounded down to a multiple of two to the power of the
/// body's bits over sixteen ([`shift`]): at most one part in 32,768 of the
/// body. A decision charges the rounded part to the cached budget and the
/// remainder to the uncached one, the dearer of the two. So an end
/// corrects each input budget by exactly what its decision charged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Held {
    tokens: u32,
    units: u16,
}

impl Held {
    /// The part `cached` of a body of `tokens` tokens: never more than the
    /// body.
    pub(crate) fn of(tokens: u32, cached: u32) -> Self {
        let units = cached.min(tokens) >> shift(tokens);
        // A body's part in its own units fits sixteen bits: the body does.
        let units = u16::try_from(units).unwrap_or(u16::MAX);
        Self { tokens, units }
    }

    /// The tokens of the part: what the cached budget is charged.
    pub(crate) const fn cached(self) -> u32 {
        // Sixteen bits widened: no bit is lost.
        (self.units as u32) << shift(self.tokens)
    }

    /// The body as a judge asks it of each amount ([`Parted`]).
    pub(super) fn parted(self) -> Parted {
        Parted {
            tokens: f64::from(self.tokens),
            cached: f64::from(self.cached()),
        }
    }
}

/// The bits by which a body of `tokens` tokens runs past sixteen: none
/// under 65,536 tokens. A part of the body counted in units of two to this
/// power fits sixteen bits ([`Held`]).
const fn shift(tokens: u32) -> u32 {
    (u32::BITS - tokens.leading_zeros()).saturating_sub(u16::BITS)
}

/// What the limits of one admission charged a request, kept from its
/// decision to its lease's end, where the limits true it up ([`true_up`]).
/// Sixteen bytes.
///
/// A request that was charged before takes the word made again
/// ([`Self::again`]): a later decision of its call, a retry and a ticket's
/// turn charge nothing, and the decision that charged hands them no word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Charged {
    /// The fingerprint of the request's tenant, zero where it states none:
    /// the key of its counter under a limit by tenant.
    tenant: u64,
    /// The tokens charged: the size of its body that the request's host
    /// stated at its first decision, zero where it stated none.
    tokens: u32,
    /// The part of those tokens that the decision charged as cached, in
    /// the units of a body of that size ([`Held`]): nothing where the
    /// decision took no estimate.
    cached: u16,
    /// The admission's place among those of its document that state a
    /// limit.
    admission: u8,
    /// The limits of tokens that took the request's part, a bit a limit by
    /// its place in the admission's list ([`LIMITS`]), and above them
    /// whether the word was made again, and with what size ([`Again`]).
    pub(super) marks: u8,
}

impl Charged {
    /// The word of a request that no limit of tokens charged. It is kept
    /// nowhere, and no limit reads its request's end.
    pub(crate) const NONE: Self = Self {
        tenant: 0,
        tokens: 0,
        cached: 0,
        admission: 0,
        marks: 0,
    };

    /// The word of a request that the limits `limits` passed at its first
    /// decision: `charged` are those that charged it ([`judge_marking`]),
    /// `admission` their admission's place, and `tokens` the size the
    /// request stated. The word keeps the limits of tokens among them.
    ///
    /// [`judge_marking`]: super::judge_marking
    pub(crate) fn first(
        limits: &[Limit],
        admission: usize,
        charged: u8,
        tenant: u64,
        tokens: u32,
    ) -> Self {
        Self::of(
            admission,
            charged & of_tokens(limits, tenant),
            tenant,
            tokens,
        )
    }

    /// The word made again, for a request that was charged before and is
    /// charged nothing now. It names every limit of tokens of `limits`
    /// that can read a request of `tenant`, and the size the request
    /// states now, `tokens`. A request that states none takes a word with
    /// no prompt part: its prompt was charged at its first decision, or
    /// never where no decision of it stated one.
    ///
    /// The word says that it was made again ([`Again`]). It may name a
    /// limit that took nothing of the request at its first decision: one
    /// that does not enforce and had no room, and a table that passed the
    /// request's tenant uncounted. Such a table gives nothing back to the
    /// word's end, so the counter that another request of the tenant made
    /// since keeps what that request took ([`Tenants::true_up`]).
    ///
    /// `gives` says that the limits in force charged the request at its
    /// first decision: its caller knows that the decision stood under
    /// them. Where it cannot know, a limit of `limits` may have begun to
    /// count tokens since, behind a pushed document. The word's end then
    /// gives nothing back and takes alone ([`Again::Taking`]).
    ///
    /// [`Tenants::true_up`]: super::Tenants::true_up
    pub(crate) fn again(
        limits: &[Limit],
        admission: usize,
        tenant: u64,
        tokens: u32,
        gives: bool,
    ) -> Self {
        let word = Self::of(admission, of_tokens(limits, tenant), tenant, tokens);
        let again = match tokens {
            _ if !word.any() => Again::No,
            0 => Again::Unsized,
            _ if gives => Again::Sized,
            _ => Again::Taking,
        };
        Self {
            marks: word.marks | again as u8,
            ..word
        }
    }

    /// The word with the part of its tokens that the request's decision
    /// charged as cached, `cached` tokens of them ([`Held`]): of the
    /// decision that took an estimate ([`judge_estimated`]), and of a word
    /// made again whose caller kept that part, as a ticket does for its
    /// turn. The request's end then corrects each input budget by what it
    /// was charged ([`true_up`]). The part is held to the word's tokens,
    /// so a word of no limit and a word with no prompt part keep none.
    ///
    /// [`judge_estimated`]: super::judge_estimated
    #[must_use]
    pub(crate) fn holding(self, cached: u32) -> Self {
        Self {
            cached: Held::of(self.tokens, cached).units,
            ..self
        }
    }

    /// A word of `limits`, and the word of none where it names no limit,
    /// or where the admission's place is past what a word names.
    fn of(admission: usize, limits: u8, tenant: u64, tokens: u32) -> Self {
        let Ok(admission) = u8::try_from(admission) else {
            return Self::NONE;
        };
        if limits == 0 {
            return Self::NONE;
        }
        Self {
            tenant,
            tokens,
            cached: 0,
            admission,
            marks: limits,
        }
    }

    /// Whether a limit of tokens took the request's part: a word of none
    /// is kept nowhere. A word that names no limit bears no other mark.
    pub(crate) const fn any(&self) -> bool {
        self.marks != 0
    }

    /// The admission's place among those of its document that state a
    /// limit.
    pub(crate) const fn admission(&self) -> usize {
        self.admission as usize
    }

    /// The tokens that the request's decision charged as cached
    /// ([`Self::holding`]): what a ticket keeps for its request's turn.
    pub(crate) const fn cached(&self) -> u32 {
        let held = Held {
            tokens: self.tokens,
            units: self.cached,
        };
        held.cached()
    }

    /// Whether the word was made as `again` says: one test of its last
    /// byte. Asked of the three words made again, and of none else.
    pub(super) const fn is(&self, again: Again) -> bool {
        self.marks & again as u8 != 0
    }
}

/// The limits of `limits` that true a request of `tenant` up, a bit a
/// limit by its place: each that states an amount of tokens, less a limit
/// by tenant for a request that states no tenant, which it never counts.
fn of_tokens(limits: &[Limit], tenant: u64) -> u8 {
    let trues =
        |limit: &Limit| limit.counts_tokens() && (tenant != 0 || limit.by != RateLimitBy::Tenant);
    let places = limits.iter().enumerate().filter(|(_, limit)| trues(limit));
    places.fold(0, |word, (place, _)| word | bit(place))
}

/// The three counts that a request's good end states: the tokens of its
/// prompt, those of its answer, and the part of the prompt that came from
/// a cache. Zero where the end states none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndCounts {
    pub(crate) tokens_in: u32,
    pub(crate) tokens_out: u32,
    pub(crate) tokens_cached: u32,
}

/// Trues up the limits of `limits` that charged a request, at its good
/// end: `charged` is the word of its charge, and `counts` are the end's.
/// `by_kind` says whether a limit of the list states a kind
/// ([`Limit::counts_by_kind`]), as the engine keeps the word beside the
/// list. Its caller hands the good ends alone: a request that failed
/// keeps its charge.
///
/// Each limit of the word takes the output's tokens and the prompt's true
/// count, less the tokens charged ([`Limit::true_up`]). An end that
/// states no count of its prompt takes the output, and the prompt's
/// charge stands. So it is for a word with no prompt part
/// ([`Charged::again`]). A word made again gives nothing back to a table
/// that has passed a tenant uncounted ([`Tenants::true_up`]). One that
/// takes alone gives nothing back to any counter ([`Again::Taking`]): its
/// end takes what the request used beyond its size, and nothing else.
///
/// An end that states neither count moves nothing, and reads no clock:
/// `now` is asked the instant behind that test alone. So it is for the
/// end of a word that takes alone, where the request used no more than
/// its size.
///
/// A limit that states a kind corrects each kind's budget, and counts the
/// end's tokens by kind ([`true_up_by_kind`]): a list with such a limit
/// reads the end's three counts there, and a list with none runs the body
/// below alone, on the one number its limits read.
///
/// [`Tenants::true_up`]: super::Tenants::true_up
pub(crate) fn true_up(
    limits: &[Limit],
    by_kind: bool,
    charged: Charged,
    counts: EndCounts,
    now: impl FnOnce() -> u64,
) {
    let stated = !charged.is(Again::Unsized) && counts.tokens_in != 0;
    let prompt = if stated {
        f64::from(counts.tokens_in) - f64::from(charged.tokens)
    } else {
        0.0
    };
    let delta = prompt + f64::from(counts.tokens_out);
    // The test of a list with no limit by kind stands first, as it stood:
    // an end that moves its one number runs nothing more ahead of the
    // clock. A list with a limit by kind still reads an end that this test
    // would drop where the end states either count: its cached part moves
    // two budgets where its sum moves none.
    if delta == 0.0 || (delta < 0.0 && charged.is(Again::Taking)) {
        let read = by_kind && (stated || counts.tokens_out != 0);
        if !read {
            return;
        }
    }
    // The one read of the clock, for both lists.
    let now = now();
    if by_kind {
        // The word's parts go out of line by value, each alone: the whole
        // word handed there would stand in memory for every list.
        let read = EndCounts {
            tokens_in: if stated { counts.tokens_in } else { 0 },
            ..counts
        };
        let (marks, tenant, cached) = (charged.marks, charged.tenant, charged.cached());
        true_up_by_kind(limits, marks, tenant, cached, delta, read, now);
        return;
    }
    let again = charged.marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            limit.true_up(charged.tenant, delta, now, again);
        }
    }
}

/// [`true_up`] under a list with a limit that states a kind, out of line:
/// a list with none runs no instruction of it. The word of the charge
/// comes in its parts: `marks` names the limits that took the request's
/// part, a bit a limit, and says how the word was made ([`Again`]),
/// `tenant` is the request's, and `charged` are the tokens that its
/// decision charged as cached ([`Charged::cached`]). `delta` is what the
/// end adds to the tokens of every kind together. `read` are the end's
/// counts as the word reads them: its `tokens_in` is zero where the end
/// states no prompt, and for a word with no prompt part. Each limit of the
/// word takes its part of the end ([`Ended`]): one that states no kind the
/// tokens of every kind together, and one that states a kind each kind's
/// part too, with the end's tokens counted by kind.
///
/// The tokens of every kind take `delta`: the answer's tokens and the
/// prompt's part, its true count less the tokens charged. The output
/// takes the answer's tokens: its decision charged none. The cached input
/// was charged the part that its decision estimated, nothing where it took
/// no estimate: it takes the cached tokens less that part. They are the
/// count the end states, held to the prompt's own count. The uncached
/// input was charged the rest of the body, so it takes the prompt's part
/// less the cached tokens, and the charged part back. The input was
/// charged the whole body: it takes the prompt's part alone.
///
/// An end whose sum moves nothing is still read where it states a prompt:
/// its cached part moves two budgets, and its tokens are counted. One
/// that states neither count is not handed here: its caller reads no
/// clock for it, and `now` is the instant it read for this end. An end
/// that states no prompt leaves both input budgets as its decision charged
/// them.
///
/// A word that takes alone ([`Again::Taking`]) gives no budget anything
/// back: each part of its end that would give is nothing, and its tokens
/// are counted as any other end's.
#[inline(never)]
fn true_up_by_kind(
    limits: &[Limit],
    marks: u8,
    tenant: u64,
    charged: u32,
    delta: f64,
    read: EndCounts,
    now: u64,
) {
    let input = read.tokens_in;
    let cached = read.tokens_cached.min(input);
    let (held, output) = (f64::from(cached), f64::from(read.tokens_out));
    // The prompt's part: whole numbers under two to the fifty-third, so
    // the difference is exact.
    let prompt = delta - output;
    // What the decision charged as cached moves between the two input
    // budgets where the end states its prompt, and nowhere else.
    let charged = if input == 0 { 0.0 } else { f64::from(charged) };
    let mut deltas = [
        delta,
        output,
        prompt - held + charged,
        held - charged,
        prompt,
    ];
    if marks & Again::Taking as u8 != 0 {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [input - cached, cached, read.tokens_out].map(u64::from),
    };
    let again = marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if marks & bit(place) != 0 {
            limit.true_up(tenant, &end, now, again);
        }
    }
}

/// The limits' part of a word that ends untrued: `charged` is the word of
/// a request whose end failed, or that was given up, and `limits` are
/// those of its admission. Such an end states no count, so the request
/// keeps its charge. The part that its decision charged as cached was an
/// estimate ([`Charged::holding`]), and no count confirmed it. The request
/// may be asked again, by a retry or a later ask of its call, and that
/// ask's word is handed no part ([`Charged::again`]): its end settles
/// against a whole body charged as uncached. So each limit of the word
/// moves the part from its cached budget to its uncached one here, and the
/// charge stands as with no estimate.
///
/// A word that takes alone gives the cached budget nothing back
/// ([`Again::Taking`]). No token is counted by kind: what a failed attempt
/// used is never told. A word that holds no part moves nothing and reads
/// no clock: `now` is asked behind that test alone, as under every list
/// with no limit by kind.
#[cold]
#[inline(never)]
pub(crate) fn untrued(limits: &[Limit], charged: Charged, now: impl FnOnce() -> u64) {
    let cached = charged.cached();
    if cached == 0 {
        return;
    }
    let part = f64::from(cached);
    let mut deltas = [0.0, 0.0, part, -part, 0.0];
    if charged.is(Again::Taking) {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        kinds: [0; KINDS.len()],
    };
    let again = charged.marks & !LIMITS != 0;
    let now = now();
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            limit.true_up(charged.tenant, &end, now, again);
        }
    }
}
