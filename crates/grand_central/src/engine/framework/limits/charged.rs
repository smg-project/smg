//! What the limits of one admission charged a request, and what the
//! request's end settles of it.
//!
//! The charge is one word ([`Charged`]), kept from the request's decision
//! to its lease's end. It says how it was made ([`Again`]). A good end
//! trues the word's limits up by the counts it states ([`EndCounts`],
//! [`true_up`]). An end that states none keeps the charge.

use super::{bit, Ended, Limit, LIMITS, LIMIT_BITS};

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
    /// that issued the ticket. It names every limit of tokens, so it
    /// cannot say what the request took of a table that has passed a
    /// tenant uncounted: such a table gives nothing back to its end
    /// ([`Tenants::true_up`]). Every other counter settles both ways.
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
    /// the key of its counter under each limit.
    tenant: u64,
    /// The tokens charged: the size of its body that the request's host
    /// stated at its first decision, zero where it stated none.
    tokens: u32,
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
        Self::of(admission, charged & of_tokens(limits), tenant, tokens)
    }

    /// The word made again, for a request that was charged before and is
    /// charged nothing now. It names every limit of tokens of `limits`,
    /// and the size the request states now, `tokens`. A request that
    /// states none takes a word with no prompt part: its prompt was
    /// charged at its first decision, or never where no decision of it
    /// stated one.
    ///
    /// The word says that it was made again ([`Again`]). It may name a
    /// limit that took nothing of the request at its first decision: a
    /// table that passed the request's tenant uncounted. Such a table
    /// gives nothing back to the word's end, so the counter that another
    /// request of the tenant made since keeps what that request took
    /// ([`Tenants::true_up`]).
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
        let word = Self::of(admission, of_tokens(limits), tenant, tokens);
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

    /// Whether the word was made as `again` says: one test of its last
    /// byte. Asked of the three words made again, and of none else.
    pub(super) const fn is(&self, again: Again) -> bool {
        self.marks & again as u8 != 0
    }
}

/// The limits of `limits` that true a request up, a bit a limit by its
/// place: each that states an amount of tokens.
fn of_tokens(limits: &[Limit]) -> u8 {
    let places = limits
        .iter()
        .enumerate()
        .filter(|(_, limit)| limit.counts_tokens());
    places.fold(0, |word, (place, _)| word | bit(place))
}

/// The two counts that a request's good end states: the tokens of its
/// prompt and those of its answer. Zero where the end states none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndCounts {
    pub(crate) tokens_in: u32,
    pub(crate) tokens_out: u32,
}

/// Trues up the limits of `limits` that charged a request, at its good
/// end: `charged` is the word of its charge, and `counts` are the end's.
/// `with_output` says whether a limit of the list states the output's
/// budget ([`Limit::counts_output`]), as the engine keeps the word beside
/// the list. Its caller hands the good ends alone: a request that failed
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
/// A limit that states the output's budget charges it the answer's
/// tokens, and counts them ([`true_up_with_output`]): a list with such a
/// limit reads the end's two counts there, and a list with none runs the
/// body below alone, on the one number its limits read.
///
/// [`Tenants::true_up`]: super::Tenants::true_up
pub(crate) fn true_up(
    limits: &[Limit],
    with_output: bool,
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
    // The test of a list with no budget of the output stands first: an end
    // that moves its one number runs nothing more ahead of the clock. A
    // list with such a budget still reads an end that this test would drop
    // where the end states an answer: its tokens are the output's, where
    // its sum moves no tokens of every kind together.
    if delta == 0.0 || (delta < 0.0 && charged.is(Again::Taking)) {
        let read = with_output && counts.tokens_out != 0;
        if !read {
            return;
        }
    }
    // The one read of the clock, for both lists.
    let now = now();
    if with_output {
        // The word's parts go out of line by value, each alone: the whole
        // word handed there would stand in memory for every list.
        let (marks, tenant) = (charged.marks, charged.tenant);
        true_up_with_output(limits, marks, tenant, delta, counts.tokens_out, now);
        return;
    }
    let again = charged.marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if charged.marks & bit(place) != 0 {
            limit.true_up(charged.tenant, delta, now, again);
        }
    }
}

/// [`true_up`] under a list with a limit that states the output's budget,
/// out of line: a list with none runs no instruction of it. The word of
/// the charge comes in its parts: `marks` names the limits that took the
/// request's part, a bit a limit, and says how the word was made
/// ([`Again`]), and `tenant` is the request's. `delta` is what the end
/// adds to the tokens of every kind together: the answer's tokens and the
/// prompt's part, its true count less the tokens charged. `output` are
/// the answer's tokens: the output's budget takes them whole, for its
/// decision charged none. Each limit of the word takes its part of the
/// end ([`Ended`]): one that states no budget of the output the tokens of
/// every kind together, and one that states it the output too, with the
/// answer's tokens counted.
///
/// An end whose sum moves nothing is still read where it states an
/// answer. One that states neither count is not handed here: its caller
/// reads no clock for it, and `now` is the instant it read for this end.
///
/// A word that takes alone ([`Again::Taking`]) gives no budget anything
/// back: each part of its end that would give is nothing, and its output
/// is counted as any other end's.
#[inline(never)]
fn true_up_with_output(
    limits: &[Limit],
    marks: u8,
    tenant: u64,
    delta: f64,
    output: u32,
    now: u64,
) {
    let mut deltas = [delta, f64::from(output)];
    if marks & Again::Taking as u8 != 0 {
        deltas = deltas.map(|part| part.max(0.0));
    }
    let end = Ended {
        deltas,
        output: u64::from(output),
    };
    let again = marks & !LIMITS != 0;
    for (place, limit) in limits.iter().enumerate() {
        if marks & bit(place) != 0 {
            limit.true_up(tenant, &end, now, again);
        }
    }
}
