//! A pair's decision: how the engine places a request on a prefill and a decode.

use super::{
    binding_labels::{debug_assert_held, debug_assert_sides_held},
    carries_a_column, classed, counts_no_place, filter, keeps_its_first, live_sides,
    number_not_counted,
    pair_classes::PartnerClasses,
    places, reason_of, rows_not_written, run_pair_side, run_profile_joined, run_side, shed,
    target_missed, undecided, vetoed, written, AllVetoed, Buffers, ClassBits, Count, Engine,
    Filter, Half, PairPools, Planned, RowTests, Scratch, Set, ShedOver, UNWRITTEN_ROOM,
};
#[cfg(feature = "in-process")]
use super::{
    fold_survivors, run_side_drawn_written, score_survivors, single_emptied, DrawnPair, DrawnSide,
    Marks, PairDrawn, PairFallback, RefusedPlaces, WRITTEN_PAIR_FROM,
};
#[cfg(feature = "in-process")]
use crate::{engine::view::Phase, Draw};
use crate::{
    engine::{
        decision::{
            Decision, LiftedVeto, PairSide, Pick, Placing, Shed, ShedReason, Trace,
            AFFINITY_COLUMN, BINDING, NO_STAGE, PARTNERED, PARTNERS, PREFILL_GONE,
        },
        id_set::needs_index,
        sticky_sessions::SessionVerdict,
        view::{Candidate, Constraints, PoolFacts, RequestFacts, WorkerId},
    },
    stages::{
        filters::{HasCapacity, NotOverloaded, NotTried},
        pickers::target_of,
    },
};

mod shadow;

#[cfg(feature = "in-process")]
#[inline]
fn states_more_than_its_lists(facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> bool {
    !facts.session_key.is_none() || carries_a_column(facts) || counts_no_place(cx)
}

#[inline]
pub(crate) fn prefill_row(
    prefills: &[Candidate],
    (id, position): (WorkerId, u32),
) -> Option<&Candidate> {
    if let [only] = prefills {
        return (only.id == id).then_some(only);
    }
    if let Some(row) = prefills.get(position as usize).filter(|row| row.id == id) {
        return Some(row);
    }
    prefills.iter().find(|row| row.id == id)
}

#[cfg(feature = "in-process")]
mod kept {
    use std::cell::Cell;

    use super::*;

    #[inline]
    pub(in crate::engine::framework) fn prefill_classes_key(classes: &[u32]) -> u32 {
        if classes.is_empty() {
            return 0;
        }
        classes
            .iter()
            .fold(0x811c_9dc5_u32, |h, &v| (h ^ v).wrapping_mul(0x0100_0193))
            .max(1)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn prefill_set_key(
        classes: &[u32],
        places: Option<&[u32]>,
        rows: usize,
    ) -> u32 {
        let key = prefill_classes_key(classes);
        let Some(places) = places
            .filter(|p| key != 0 && !(p.len() == rows && p.iter().copied().eq(0..rows as u32)))
        else {
            return key;
        };
        (key ^ prefill_classes_key(places).rotate_left(13))
            .wrapping_mul(0x0100_0193)
            .max(1)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct PrefillOrigin {
        pub(crate) profile: u16,
        pub(crate) set_key: u32,
    }

    /// Decode profile and partner-list selection of a pick that consumed a normal decode turn.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct DecodeOrigin {
        pub(crate) profile: u16,
        pub(crate) among_first: bool,
    }

    /// Normal decode turn lent across one retry ask of the same placing call.
    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct DecodeTurn {
        pub(crate) place: u32,
        pub(crate) profile: u16,
        pub(crate) partners_id: u32,
    }

    pub(crate) type PairTurns = (Option<PrefillOrigin>, Option<DecodeOrigin>);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct KeptTurn {
        pub(crate) prefill: bool,
        pub(crate) place: u32,
        pub(crate) profile: u16,
        pub(crate) key: u32,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum LeftTurn {
        Prefill(u32, PrefillOrigin),
        Decode((u32, u32), DecodeOrigin),
    }

    thread_local! {
        static LEFT: Cell<Option<LeftTurn>> = const { Cell::new(None) };
        static LOST: Cell<Option<(KeptTurn, *const [WorkerId])>> = const { Cell::new(None) };
    }

    /// Restores the outer call's lent turn when dropped.
    pub(crate) struct Lent(Option<(KeptTurn, *const [WorkerId])>);

    impl Lent {
        pub(crate) fn leave(lost: Option<LeftTurn>) {
            LEFT.set(lost);
        }

        pub(crate) fn left() -> Option<LeftTurn> {
            LEFT.take()
        }

        #[cfg(test)]
        pub(crate) fn of(turn: Option<DecodeTurn>, missed: &[WorkerId]) -> Self {
            let kept = turn.map(|t| KeptTurn {
                prefill: false,
                place: t.place,
                profile: t.profile,
                key: t.partners_id,
            });
            Self::turn(kept, missed)
        }

        pub(crate) fn turn(turn: Option<KeptTurn>, missed: &[WorkerId]) -> Self {
            Self(LOST.replace(turn.map(|t| (t, std::ptr::from_ref(missed)))))
        }
    }

    impl Drop for Lent {
        fn drop(&mut self) {
            LOST.set(self.0);
        }
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn kept_turn(
        prefill: bool,
        index: u16,
        profile: Planned<'_>,
        cx: &Constraints<'_>,
        key: u32,
    ) -> Option<u32> {
        let (turn, missed) = LOST.get()?;
        let ok = turn.prefill == prefill
            && std::ptr::eq(missed, cx.excluded)
            && turn.profile == index
            && turn.key != 0
            && turn.key == key
            && keeps_its_first(profile);
        ok.then_some(turn.place)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn kept_decode(
        index: u16,
        profile: Planned<'_>,
        cx: &Constraints<'_>,
        partners_id: u32,
    ) -> Option<u32> {
        kept_turn(false, index, profile, cx, partners_id)
    }

    #[cold]
    #[inline(never)]
    pub(in crate::engine::framework) fn side_asked_again<const TOP: bool>(
        (profile, index): (Planned<'_>, u16),
        (facts, pool, cx): (&RequestFacts<'_>, &PoolFacts<'_>, &Constraints<'_>),
        set: Set<'_>,
        buf: &mut Buffers,
        turns: bool,
        partners: Option<(&PairPools<'_>, u32, bool)>,
        room: &mut Decision,
    ) {
        let key = match partners {
            Some((pools, class, firsts)) => pools.partner_id(class, firsts),
            None => set
                .partnered
                .map_or(0, |c| prefill_set_key(c, cx.places, set.candidates.len())),
        };
        let Some(kept) = (!buf.turnless)
            .then(|| kept_turn(TOP, index, profile, cx, key))
            .flatten()
        else {
            return run_side::<true, TOP>(
                profile, index, facts, pool, set, cx, buf, None, turns, room,
            );
        };
        let rows = set.candidates;
        let emptied = (!fold_survivors(facts, set, cx, buf))
            .then(|| filter(profile, facts, cx, buf, set))
            .flatten();
        let lifted = emptied.map_or(LiftedVeto::None, |_| buf.lifted);
        let pick = (lifted != LiftedVeto::Liveness)
            .then(|| buf.keep_place::<TOP>(profile, index, facts, pool, rows, kept, lifted))
            .flatten();
        *room = match (pick, emptied) {
            (Some(pick), _) => pick,
            (None, Some(by)) => single_emptied(profile, index, facts, pool, rows, by, buf, None),
            (None, None) => score_survivors(profile, index, facts, pool, rows, buf, None),
        };
    }
}

#[cfg(all(test, feature = "in-process"))]
pub(crate) use kept::DecodeTurn;
#[cfg(feature = "in-process")]
pub(super) use kept::{
    kept_decode, kept_turn, prefill_classes_key, prefill_set_key, side_asked_again,
};
#[cfg(feature = "in-process")]
pub(crate) use kept::{DecodeOrigin, KeptTurn, LeftTurn, Lent, PairTurns, PrefillOrigin};
#[derive(Clone, Copy, Debug)]
pub(crate) enum FollowsBy {
    #[cfg(feature = "in-process")]
    Pair(bool),
    Seed(u64),
    Request,
}

#[cfg(test)]
thread_local! {
    static DECODE_PARTNER_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn take_decode_partner_rows() -> usize {
    DECODE_PARTNER_ROWS.with(|count| count.replace(0))
}

#[derive(Clone, Copy)]
enum SoftMode<'a> {
    None,
    One(&'a dyn Filter),
    Bits { all_mask: u64 },
    Words { count: usize },
    Ordered,
}

fn soft_mode(profile: &super::Profile) -> SoftMode<'_> {
    let mut other = profile
        .filters
        .iter()
        .filter(|f| f.soft() && f.name() != NotTried.name());
    let Some(first) = other.next() else {
        return SoftMode::None;
    };
    let mut count = 1usize;
    let mut row_wise = first.row_wise();
    for next in other {
        count += 1;
        row_wise &= next.row_wise();
    }
    if !row_wise {
        SoftMode::Ordered
    } else if count == 1 {
        SoftMode::One(&**first)
    } else if count <= u64::BITS as usize {
        SoftMode::Bits {
            all_mask: !0u64 << (u64::BITS as usize - count),
        }
    } else {
        SoftMode::Words { count }
    }
}

#[cold]
#[inline(never)]
fn can_steer_decodes(
    pools: &PairPools<'_>,
    decode_profile: &super::Profile,
    decode_facts: &RequestFacts<'_>,
    decode_cx: &Constraints<'_>,
) -> bool {
    if !decode_profile
        .filters
        .iter()
        .any(|f| f.soft() && f.name() == NotTried.name())
    {
        return false;
    }
    let tabled = !pools.table.is_empty();
    let width = pools.decode_width();
    pools.decode_places.is_none_or(|p| {
        let in_places = |i: u32| {
            decode_cx
                .places
                .is_none_or(|pl| pl.binary_search(&i).is_ok())
        };
        let paired = |&i: &u32, id: &WorkerId| {
            in_places(i)
                && pools.decodes.get(i as usize).is_some_and(|d| {
                    d.id == *id && d.pair_class != 0 && (!tabled || (d.pair_class as usize) < width)
                })
        };
        decode_facts
            .tried
            .iter()
            .chain(decode_cx.excluded)
            .any(|id| p.get(id).is_some_and(|i| paired(i, id)))
    })
}

fn eval_soft_bits(
    (profile, facts, cx): (&super::Profile, &RequestFacts<'_>, &Constraints<'_>),
    d: &Candidate,
    all_mask: u64,
    floor: u64,
) -> Option<u64> {
    let mut mask = 0u64;
    let mut bit = 1u64 << 63;
    let mut rem = all_mask;
    for soft in profile
        .filters
        .iter()
        .filter(|f| f.soft() && f.name() != NotTried.name())
    {
        rem ^= bit;
        if soft.keep(facts, d, cx) {
            mask |= bit;
        } else if (mask | rem) < floor {
            return None;
        }
        bit >>= 1;
    }
    Some(mask)
}

#[cold]
#[inline(never)]
fn eval_soft_words(
    (profile, facts, cx): (&super::Profile, &RequestFacts<'_>, &Constraints<'_>),
    d: &Candidate,
    out: &mut [u64],
) -> bool {
    out.fill(0);
    let mut all = true;
    for (idx, soft) in profile
        .filters
        .iter()
        .filter(|f| f.soft() && f.name() != NotTried.name())
        .enumerate()
    {
        if soft.keep(facts, d, cx) {
            out[idx / 64] |= 1u64 << (63 - (idx % 64));
        } else {
            all = false;
        }
    }
    all
}

#[cold]
#[inline(never)]
fn run_soft_ordered(
    profile: &super::Profile,
    facts: &RequestFacts<'_>,
    decodes: &[Candidate],
    pass_cx: &Constraints<'_>,
    buf: &mut Buffers,
) {
    for soft in profile
        .filters
        .iter()
        .filter(|f| f.soft() && f.name() != NotTried.name())
    {
        buf.retain_soft(soft, facts, decodes, pass_cx);
    }
}

fn note_u64(
    mask: u64,
    (best, seen): (&mut u64, bool),
    first: Option<(&mut u64, bool)>,
) -> (std::cmp::Ordering, std::cmp::Ordering) {
    let rank = |b: &mut u64, s: bool| {
        if !s || mask > *b {
            *b = mask;
            std::cmp::Ordering::Greater
        } else if mask == *b {
            std::cmp::Ordering::Equal
        } else {
            std::cmp::Ordering::Less
        }
    };
    (
        rank(best, seen),
        first.map_or(std::cmp::Ordering::Less, |(b, s)| rank(b, s)),
    )
}

fn rank_words(row: &[u64], best: &mut [u64], seen: bool) -> std::cmp::Ordering {
    let ord = if seen {
        row.cmp(best)
    } else {
        std::cmp::Ordering::Greater
    };
    if ord == std::cmp::Ordering::Greater {
        best.copy_from_slice(row);
    }
    ord
}

fn trim_tiers(open: usize, [soft, hard]: &mut [Vec<u32>; 2]) -> bool {
    if soft.len() == open {
        soft.clear();
        hard.clear();
    } else if hard.len() == open || hard.len() == soft.len() {
        hard.clear();
    }
    !soft.is_empty() || !hard.is_empty()
}

#[cold]
#[inline(never)]
fn scan_steered_decodes(
    pools: &PairPools<'_>,
    (profile, hard_facts, hard_cx): (Planned<'_>, &RequestFacts<'_>, &Constraints<'_>),
    (tried_facts, tried_cx): (&RequestFacts<'_>, &Constraints<'_>),
    asked_whole: bool,
    mode: SoftMode<'_>,
    firsts_open: &mut dyn FnMut(&[u32], &mut Buffers) -> bool,
    scratch: &mut Scratch,
) -> (u32, u32) {
    use std::cmp::Ordering;

    let decodes = pools.decodes;
    let table = pools.table;
    let tabled = !table.is_empty();
    let width = pools.decode_width();
    scratch.classes.clear();
    scratch.retry.active = false;
    let track_first = tabled && !pools.first.is_empty() && !matches!(mode, SoftMode::None);
    let precomputed_first = track_first
        .then_some(pools.classes)
        .flatten()
        .map(PartnerClasses::first_listed_bits);
    if tabled {
        scratch.marks.reset(width);
        scratch.retry.hard.prepare(width);
        scratch.retry.soft.prepare(width);
        scratch.retry.done.prepare(width);
        if track_first {
            if precomputed_first.is_none() {
                pools.first.listed(width, &mut scratch.retry.first_listed);
            }
            scratch.retry.first_soft.prepare(width);
        }
    } else {
        scratch.retry.classes[0].clear();
        scratch.retry.classes[1].clear();
        scratch.retry.firsts[0].clear();
        scratch.retry.firsts[1].clear();
    }
    if matches!(mode, SoftMode::Ordered) {
        scratch.decode.kept.clear();
    }
    if let SoftMode::Words { count } = mode {
        let nwords = count.div_ceil(64);
        for w in &mut scratch.retry.words {
            w.clear();
            w.resize(nwords, 0);
        }
    }
    let class_counts =
        (tabled && !asked_whole && !matches!(mode, SoftMode::Ordered) && tried_cx.places.is_none())
            .then_some(pools.classes)
            .flatten()
            .filter(|pc| decodes.len() == pc.decodes().len())
            .map(|pc| (pc.decode_class_counts(), pc.nonempty_decode_classes()));
    let mut undone_classes = match class_counts {
        Some((_, nonempty)) => nonempty,
        None => width.saturating_sub(1),
    };
    if tabled && !asked_whole && undone_classes == 0 {
        scratch.firsts.clear();
        return (0, 0);
    }
    let tried_set = needs_index(tried_facts.tried, tried_cx.excluded).then(|| {
        scratch
            .decode
            .exclusions
            .prepare(tried_facts.tried, tried_cx.excluded)
    });
    let is_tried = |d: &Candidate| match tried_set {
        Some(ids) => ids.contains(d.id),
        None => !NotTried.keep(tried_facts, d, tried_cx),
    };
    let is_first_listed = |class: u32, retry: &super::RetryTiers| -> bool {
        let words = precomputed_first.unwrap_or_else(|| retry.first_listed.words());
        ClassBits::has_in(words, class)
    };
    let mut saw_tried = pools.decode_places.is_some();
    let mut any_hard = false;
    let mut open_marks = 0usize;
    let mut soft_top_classes = 0usize;
    let mut any_untried = false;
    let mut any_first_untried = false;
    let mut untried_count = 0usize;
    let mut first_untried_count = 0usize;
    let mut at_top = false;
    let mut best_mask = 0u64;
    let mut first_best_mask = 0u64;
    if let Some((counts, _)) = class_counts {
        if scratch.retry.class_counts.len() < width {
            scratch.retry.class_counts.resize(width, 0);
        }
        scratch.retry.touched_classes.clear();
        if let Some(places) = pools.decode_places {
            scratch.retry.tried_rows.clear();
            for id in tried_facts.tried.iter().chain(tried_cx.excluded) {
                if let Some(&pos) = places.get(id) {
                    if let Some(d) = decodes.get(pos as usize) {
                        if d.id == *id && d.pair_class != 0 && (d.pair_class as usize) < width {
                            scratch.retry.tried_rows.push(pos);
                        }
                    }
                }
            }
            scratch.retry.tried_rows.sort_unstable();
            scratch.retry.tried_rows.dedup();
            for &pos in &scratch.retry.tried_rows {
                scratch.retry.class_counts[decodes[pos as usize].pair_class as usize] += 1;
            }
            for &pos in &scratch.retry.tried_rows {
                let d = &decodes[pos as usize];
                let c = d.pair_class;
                if scratch.retry.class_counts[c as usize] == counts[c as usize] {
                    if !scratch.retry.done.has(c) {
                        scratch.retry.done.insert(c);
                        undone_classes -= 1;
                    }
                    if !scratch.marks.has(c)
                        && profile
                            .hard_filters()
                            .all(|h| h.keep(hard_facts, d, hard_cx))
                    {
                        any_hard = true;
                        scratch.marks.insert(c);
                        open_marks += 1;
                    }
                }
            }
            for &pos in &scratch.retry.tried_rows {
                scratch.retry.class_counts[decodes[pos as usize].pair_class as usize] = 0;
            }
        }
    }
    let may_exit = |undone: usize, saw: bool, top: bool, top_n: usize, open_n: usize| {
        tabled && !asked_whole && undone == 0 && (saw || (top && top_n == open_n))
    };
    // Row-wise soft stages keep the lexicographic-max pass bitmask in one pass; non-row-wise soft
    // stages collect untried hard-passing rows and run ordered `retain_soft` after the loop.
    for d in places::rows(decodes, tried_cx) {
        if may_exit(
            undone_classes,
            saw_tried,
            at_top,
            soft_top_classes,
            open_marks,
        ) {
            break;
        }
        #[cfg(test)]
        DECODE_PARTNER_ROWS.with(|n| n.set(n.get() + 1));
        let class = d.pair_class;
        if class == 0 {
            continue;
        }
        let in_table = !tabled || (class as usize) < width;
        if tabled && !asked_whole {
            if !in_table {
                continue;
            }
            if scratch.retry.done.has(class) {
                if !saw_tried && is_tried(d) {
                    saw_tried = true;
                    if undone_classes == 0 {
                        break;
                    }
                }
                continue;
            }
            if let Some((counts, _)) = class_counts {
                let seen = &mut scratch.retry.class_counts[class as usize];
                if *seen == 0 {
                    scratch.retry.touched_classes.push(class);
                }
                *seen += 1;
                if *seen == counts[class as usize] {
                    scratch.retry.done.insert(class);
                    undone_classes -= 1;
                }
            }
        }
        let tried = is_tried(d);
        if tried && in_table {
            saw_tried = true;
            if tabled && !asked_whole && scratch.marks.has(class) {
                continue;
            }
        }
        if !profile
            .hard_filters()
            .all(|h| h.keep(hard_facts, d, hard_cx))
            || !in_table
        {
            continue;
        }
        any_hard = true;
        if tabled {
            if !scratch.marks.has(class) {
                scratch.marks.insert(class);
                open_marks += 1;
            }
        } else {
            scratch.classes.push(class);
        }
        if tried {
            continue;
        }
        if tabled {
            scratch.retry.hard.insert(class);
            if !matches!(mode, SoftMode::Ordered) && at_top && scratch.retry.soft.has(class) {
                continue;
            }
        } else if !matches!(mode, SoftMode::None) {
            scratch.retry.classes[1].push(class);
        }
        let first_entry = track_first && is_first_listed(class, &scratch.retry);
        let (ord, first_ord, is_top) = match mode {
            SoftMode::Ordered => {
                scratch.decode.kept.push(d.position);
                untried_count += 1;
                if first_entry {
                    first_untried_count += 1;
                    any_first_untried = true;
                }
                any_untried = true;
                continue;
            }
            SoftMode::None => (
                if any_untried {
                    Ordering::Equal
                } else {
                    Ordering::Greater
                },
                Ordering::Less,
                true,
            ),
            SoftMode::One(s) => {
                let mask = u64::from(s.keep(tried_facts, d, hard_cx)) << 63;
                let first = first_entry.then_some((&mut first_best_mask, any_first_untried));
                let (ord, first_ord) = note_u64(mask, (&mut best_mask, any_untried), first);
                (ord, first_ord, mask != 0)
            }
            SoftMode::Bits { all_mask } => {
                let floor = if !any_untried || (first_entry && !any_first_untried) {
                    0
                } else if first_entry {
                    best_mask.min(first_best_mask)
                } else {
                    best_mask
                };
                match eval_soft_bits((&profile, tried_facts, hard_cx), d, all_mask, floor) {
                    Some(mask) => {
                        let first =
                            first_entry.then_some((&mut first_best_mask, any_first_untried));
                        let (ord, first_ord) = note_u64(mask, (&mut best_mask, any_untried), first);
                        (ord, first_ord, mask == all_mask)
                    }
                    None => (Ordering::Less, Ordering::Less, false),
                }
            }
            SoftMode::Words { .. } => {
                let [row_w, best_w, first_w] = &mut scratch.retry.words;
                let is_top = eval_soft_words((&profile, tried_facts, hard_cx), d, row_w);
                let ord = rank_words(row_w, best_w, any_untried);
                let first_ord = if first_entry {
                    rank_words(row_w, first_w, any_first_untried)
                } else {
                    Ordering::Less
                };
                (ord, first_ord, is_top)
            }
        };
        match ord {
            Ordering::Greater => {
                if tabled {
                    scratch.retry.soft.clear_touched();
                    scratch.retry.soft.insert(class);
                    if is_top {
                        at_top = true;
                        soft_top_classes = 1;
                        if !scratch.retry.done.has(class) {
                            scratch.retry.done.insert(class);
                            undone_classes -= 1;
                        }
                    }
                } else {
                    scratch.retry.classes[0].clear();
                    scratch.retry.classes[0].push(class);
                }
            }
            Ordering::Equal => {
                if tabled {
                    if !scratch.retry.soft.has(class) {
                        scratch.retry.soft.insert(class);
                        if is_top {
                            soft_top_classes += 1;
                            if !scratch.retry.done.has(class) {
                                scratch.retry.done.insert(class);
                                undone_classes -= 1;
                            }
                        }
                    }
                } else {
                    scratch.retry.classes[0].push(class);
                }
            }
            Ordering::Less => {}
        }
        if first_entry {
            match first_ord {
                Ordering::Greater => {
                    scratch.retry.first_soft.clear_touched();
                    scratch.retry.first_soft.insert(class);
                }
                Ordering::Equal => {
                    scratch.retry.first_soft.insert(class);
                }
                Ordering::Less => {}
            }
            any_first_untried = true;
        }
        any_untried = true;
        if may_exit(
            undone_classes,
            saw_tried,
            at_top,
            soft_top_classes,
            open_marks,
        ) {
            break;
        }
    }
    if class_counts.is_some() {
        for c in scratch.retry.touched_classes.drain(..) {
            scratch.retry.class_counts[c as usize] = 0;
        }
    }
    if !any_hard {
        scratch.firsts.clear();
        return (0, 0);
    }
    let (key, firsts_key) = if tabled {
        (
            table.open(&scratch.marks, &mut scratch.classes),
            pools
                .first
                .open(&table, &scratch.marks, &mut scratch.firsts),
        )
    } else {
        scratch.firsts.clear();
        (super::pair_pools::dedup_key(&mut scratch.classes), 0)
    };
    let firsts = firsts_key != 0;
    if saw_tried && any_untried && (!tabled || !(at_top && soft_top_classes == open_marks)) {
        let mut use_first_soft = track_first;
        if matches!(mode, SoftMode::Ordered) {
            // Non-row-wise soft filters may hold state, so they run on one scope only: the
            // first-listed rows when `firsts_open` says a first-partner prefill opens, else all.
            let split_first = track_first
                && firsts
                && any_first_untried
                && first_untried_count < untried_count
                && scratch.firsts.len() > 1
                && firsts_open(&scratch.firsts, &mut scratch.single);
            use_first_soft = split_first;
            if split_first {
                let first_words =
                    precomputed_first.unwrap_or_else(|| scratch.retry.first_listed.words());
                scratch
                    .decode
                    .kept
                    .retain(|&i| ClassBits::has_in(first_words, decodes[i as usize].pair_class));
                run_soft_ordered(&profile, tried_facts, decodes, hard_cx, &mut scratch.decode);
                for &i in &scratch.decode.kept {
                    scratch
                        .retry
                        .first_soft
                        .insert(decodes[i as usize].pair_class);
                }
            } else {
                run_soft_ordered(&profile, tried_facts, decodes, hard_cx, &mut scratch.decode);
                if tabled {
                    for &i in &scratch.decode.kept {
                        scratch.retry.soft.insert(decodes[i as usize].pair_class);
                    }
                } else {
                    scratch.retry.classes[0].clear();
                    scratch.retry.classes[0].extend(
                        scratch
                            .decode
                            .kept
                            .iter()
                            .map(|&i| decodes[i as usize].pair_class),
                    );
                }
            }
        }
        let nonzero = |mask: u64, slot: usize| match mode {
            SoftMode::None => false,
            SoftMode::Ordered => true,
            SoftMode::One(_) | SoftMode::Bits { .. } => mask != 0,
            SoftMode::Words { .. } => scratch.retry.words[slot].iter().any(|&w| w != 0),
        };
        let best_nonzero = nonzero(best_mask, 1);
        let mut active = if matches!(mode, SoftMode::Ordered) && use_first_soft {
            scratch.retry.classes[0].clear();
            scratch.retry.classes[1].clear();
            false
        } else {
            let [soft, hard] = &mut scratch.retry.classes;
            if tabled {
                table.open(scratch.retry.soft.as_bits(), soft);
                if best_nonzero {
                    table.open(scratch.retry.hard.as_bits(), hard);
                } else {
                    hard.clear();
                }
            } else {
                soft.sort_unstable();
                soft.dedup();
                if best_nonzero {
                    hard.sort_unstable();
                    hard.dedup();
                } else {
                    hard.clear();
                }
            }
            trim_tiers(scratch.classes.len(), &mut scratch.retry.classes)
        };
        let first_nonzero = track_first && any_first_untried && nonzero(first_best_mask, 2);
        let [first_soft, first_hard] = &mut scratch.retry.firsts;
        if firsts && (!track_first || any_first_untried) {
            let bits = if use_first_soft {
                scratch.retry.first_soft.as_bits()
            } else {
                scratch.retry.soft.as_bits()
            };
            pools.first.open(&table, bits, first_soft);
            if first_nonzero {
                pools
                    .first
                    .open(&table, scratch.retry.hard.as_bits(), first_hard);
            } else {
                first_hard.clear();
            }
            active |= trim_tiers(scratch.firsts.len(), &mut scratch.retry.firsts);
        } else {
            first_soft.clear();
            first_hard.clear();
        }
        scratch.retry.active = active;
    }
    (key, firsts_key)
}

#[cold]
#[inline(never)]
fn steer_open_decodes(
    pools: &PairPools<'_>,
    (decode_profile, decode_facts, decode_cx): (Planned<'_>, &RequestFacts<'_>, &Constraints<'_>),
    asked_whole: bool,
    vetoed: AllVetoed,
    firsts_open: &mut dyn FnMut(&[u32], &mut Buffers) -> bool,
    scratch: &mut Scratch,
) -> (u32, u32) {
    let mode = soft_mode(&decode_profile);
    let (mut key, mut firsts_key) = scan_steered_decodes(
        pools,
        (decode_profile, decode_facts, decode_cx),
        (decode_facts, decode_cx),
        asked_whole,
        mode,
        firsts_open,
        scratch,
    );
    if scratch.classes.is_empty() {
        let whole = Set::side(pools.decodes, None, None).ruled(vetoed);
        let buf = &mut scratch.decode;
        buf.no_lift();
        let emptied = filter(decode_profile, decode_facts, decode_cx, buf, whole);
        let lifted = !buf.is_empty() && buf.lifted == LiftedVeto::Overload;
        buf.no_lift();
        if emptied.is_some() && lifted {
            let all = RequestFacts {
                tried: &[],
                ..*decode_facts
            };
            let pass = Constraints {
                overload_lifted: true,
                ..*decode_cx
            };
            (key, firsts_key) = scan_steered_decodes(
                pools,
                (decode_profile, &all, &pass),
                (decode_facts, decode_cx),
                asked_whole,
                mode,
                firsts_open,
                scratch,
            );
        }
    }
    (key, firsts_key)
}

#[cold]
#[inline(never)]
fn try_steer_decodes(
    pools: &PairPools<'_>,
    (decode_profile, decode_facts, decode_cx): (Planned<'_>, &RequestFacts<'_>, &Constraints<'_>),
    prefill_target: Option<u32>,
    asked_whole: bool,
    vetoed: AllVetoed,
    firsts_open: &mut dyn FnMut(&[u32], &mut Buffers) -> bool,
    scratch: &mut Scratch,
) -> Option<(u32, u32)> {
    (prefill_target.or(decode_cx.target_worker).is_none()
        && can_steer_decodes(pools, &decode_profile, decode_facts, decode_cx))
    .then(|| {
        steer_open_decodes(
            pools,
            (decode_profile, decode_facts, decode_cx),
            asked_whole,
            vetoed,
            firsts_open,
            scratch,
        )
    })
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a side's run, its retry tiers and the room of its decision"
)]
fn run_prefill_side(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    prefills: &[Candidate],
    fold: Option<RowTests>,
    cx: &Constraints<'_>,
    scratch: &mut Scratch,
    firsts: bool,
    turns: bool,
    room: &mut Decision,
) {
    let shown: &[u32] = if firsts {
        &scratch.firsts
    } else {
        &scratch.classes
    };
    let set = Set::side(prefills, None, Some(shown)).folded(fold);
    if scratch.retry.active {
        run_pair_side_preferred(
            profile,
            index,
            facts,
            pool,
            set,
            cx,
            &mut scratch.single,
            &mut scratch.retry,
            firsts,
            turns,
            room,
        );
    } else {
        run_pair_side(
            profile,
            index,
            facts,
            pool,
            set,
            cx,
            &mut scratch.single,
            turns,
            room,
        );
    }
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "a side's run, its retry tiers and the room of its decision"
)]
fn run_pair_side_preferred(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    retry: &mut super::RetryTiers,
    firsts: bool,
    turns: bool,
    room: &mut Decision,
) {
    let held = super::PreferredTiers::enter(buf, retry, firsts);
    run_pair_side(profile, index, facts, pool, set, cx, held.buf, turns, room);
}

impl Engine {
    /// Pair class `0` is outside any pairing on either side, so a host that leaves the classes
    /// unset sheds instead of pairing all with all.
    #[inline]
    pub fn decide_pair(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let mut decision = undecided();
        self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, &mut decision);
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    /// The call writes `room` on every road, whatever it held, and the caller reads the decision
    /// where it was written.
    #[expect(
        clippy::too_many_arguments,
        reason = "a pair's decision and the room its caller lends"
    )]
    pub(crate) fn decide_pair_into(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
        room: &mut Decision,
    ) {
        // A shed-over word an earlier decision left is cleared here ([`Scratch::shed_over`]).
        scratch.shed_over = None;
        scratch.retry.active = false;
        #[cfg(feature = "in-process")]
        scratch.set_decode_turn(None);
        scratch.single.reset_exclusions();
        scratch.decode.reset_exclusions();
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        if carries_a_column(facts) {
            *room = shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
            return;
        }
        if counts_no_place(decode_cx) {
            *room = number_not_counted(bare, bare.profile);
            return;
        }
        let (Some((prefills, prefill_facts)), Some((decodes, decode_facts))) = (
            pools.side(PairSide::Prefill, facts),
            pools.side(PairSide::Decode, facts),
        ) else {
            *room = shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
            return;
        };
        let entry = self.pair_entry_of(facts);
        // A binding that names no side keeps none, and neither does a request no binding takes: the
        // place an earlier decision left is forgotten here.
        scratch.found = entry.and_then(|entry| entry.sides);
        let Some(entry) = entry else {
            *room = shed(ShedReason::PolicyDeclined, BINDING, bare);
            return;
        };
        debug_assert_sides_held(entry.labels, [(prefills, cx), (decodes, decode_cx)]);
        let (binding, vetoed) = (&entry.binding, entry.vetoed);
        let canary = entry.canary.as_ref().filter(|canary| canary.takes(facts));
        let sides = canary.map_or_else(|| live_sides(binding), |canary| canary.sides());
        let ([prefill_index, decode_index], canary) = (sides, canary.is_some());
        let (Some(prefill_profile), Some(decode_profile)) =
            (self.planned(prefill_index), self.planned(decode_index))
        else {
            *room = shed(ShedReason::PolicyDeclined, BINDING, bare);
            return;
        };
        let prefill_shown = self.marks[usize::from(prefill_index)].scoped();
        let decode_shown = self.marks[usize::from(decode_index)].scoped();
        if (prefill_shown && !cx.stalled.is_empty())
            || (decode_shown && !decode_cx.stalled.is_empty())
        {
            let prefill = prefill_shown && !cx.stalled.is_empty();
            let declining = if prefill { prefill_index } else { decode_index };
            *room = rows_not_written(bare, declining);
            return;
        }
        let _prefill_opened =
            prefill_shown.then(|| prefill_profile.open(&prefill_facts, prefills, pool));
        let _decode_opened =
            decode_shown.then(|| decode_profile.open(&decode_facts, decodes, pool));
        debug_assert!(
            pools.table.validate().is_ok(),
            "the pair table is not valid: {}",
            pools
                .table
                .validate()
                .map_or_else(|clause| clause.to_string(), |()| String::new())
        );
        debug_assert!(
            pools.first.within(&pools.table).is_ok(),
            "the first partners do not stand within the pair table: {:?}",
            pools.first.within(&pools.table)
        );
        // The lifted constraints are a second value beside the stated ones, which the pair's
        // default still reads: it judges the pool with no lift.
        let lifted_run = self.weighing_lift(prefill_index, vetoed, cx);
        let run_cx = lifted_run.as_ref().unwrap_or(cx);
        // The prefill pool narrows to prefills with a partner the decode hard filters keep, before
        // the prefill picker truncates to its targets, so a pair that exists is found.
        let steered = if !decode_facts.tried.is_empty() || !decode_cx.excluded.is_empty() {
            let mut prefill_firsts_open = |first_classes: &[u32], buf: &mut Buffers| {
                if prefill_profile.hard_filters().all(|f| f.row_wise()) {
                    return places::rows(prefills, run_cx).any(|p| {
                        classed(first_classes, p.pair_class)
                            && prefill_profile
                                .hard_filters()
                                .all(|f| f.keep(&prefill_facts, p, run_cx))
                    });
                }
                buf.reserve(prefills.len());
                buf.keep_none();
                buf.open(prefills.len(), run_cx);
                buf.retain(|i| classed(first_classes, prefills[i as usize].pair_class));
                for hard in prefill_profile.hard_filters() {
                    if buf.is_empty() {
                        return false;
                    }
                    buf.retain_by(hard, &prefill_facts, prefills, run_cx);
                }
                let open = !buf.is_empty();
                buf.keep_none();
                open
            };
            try_steer_decodes(
                &pools,
                (decode_profile, &decode_facts, decode_cx),
                cx.target_worker,
                self.row_tests[usize::from(decode_index)].is_none(),
                vetoed,
                &mut prefill_firsts_open,
                scratch,
            )
        } else {
            None
        };
        let (mut key, firsts_key) = if let Some(steered) = steered {
            steered
        } else {
            let mut open = places::rows(decodes, decode_cx)
                .filter(|d| {
                    d.pair_class != 0
                        && decode_profile
                            .hard_filters()
                            .all(|f| f.keep(&decode_facts, d, decode_cx))
                })
                .map(|d| d.pair_class);
            let table = pools.table;
            let mut key = table.partnered(open.by_ref(), &mut scratch.classes, &mut scratch.marks);
            // A filter the engine does not hold itself is asked about every decode all the
            // same, in the pass's order: what it keeps of its asks stands.
            let asked_whole = self.row_tests[usize::from(decode_index)].is_none();
            if asked_whole {
                open.for_each(drop);
            }
            if scratch.classes.is_empty() {
                let whole = Set::side(decodes, None, None).ruled(vetoed);
                let buf = &mut scratch.decode;
                buf.no_lift();
                let emptied = filter(decode_profile, &decode_facts, decode_cx, buf, whole);
                let lifted = !buf.is_empty() && buf.lifted == LiftedVeto::Overload;
                buf.no_lift();
                if emptied.is_some() && lifted {
                    let all = RequestFacts {
                        tried: &[],
                        ..decode_facts
                    };
                    let pass = Constraints {
                        overload_lifted: true,
                        ..*decode_cx
                    };
                    let hard = || decode_profile.hard_filters();
                    let mut kept = places::rows(decodes, decode_cx)
                        .filter(|d| d.pair_class != 0 && hard().all(|f| f.keep(&all, d, &pass)))
                        .map(|d| d.pair_class);
                    key = table.partnered(kept.by_ref(), &mut scratch.classes, &mut scratch.marks);
                    if asked_whole {
                        kept.for_each(drop);
                    }
                }
            }
            let firsts_key = pools
                .first
                .open(&pools.table, &scratch.marks, &mut scratch.firsts);
            (key, firsts_key)
        };
        scratch.single.no_lift();
        let mut firsts = firsts_key != 0;
        let prefill_fold = || self.row_tests[usize::from(prefill_index)];
        let placed = self.places_side(entry, prefill_index, PairSide::Prefill, &prefill_facts);
        let mut prefill_full = false;
        let mut prefill = if placed {
            self.placed_prefill::<false>(
                (firsts, binding.shadow.is_some()),
                binding,
                (prefill_index, &prefill_profile),
                &prefill_facts,
                pool,
                (prefills, pools.prefill_places),
                run_cx,
                Some(&mut prefill_full),
                scratch,
            )
        } else {
            undecided()
        };
        if !placed {
            run_prefill_side(
                prefill_profile,
                prefill_index,
                &prefill_facts,
                pool,
                prefills,
                prefill_fold(),
                run_cx,
                scratch,
                firsts,
                self.set_turns[usize::from(prefill_index)],
                &mut prefill,
            );
        }
        if firsts {
            let stands = match &prefill {
                Decision::Pick(_) => true,
                Decision::Shed(refused) if refused.reason != ShedReason::PolicyDeclined => {
                    let takes = Half::new(
                        prefill_profile,
                        prefill_index,
                        &prefill_facts,
                        prefills,
                        run_cx,
                    );
                    if takes.waits_among(&scratch.firsts) {
                        let limit = HasCapacity.name();
                        *room =
                            shed(reason_of(limit), limit, refused.trace).of_side(PairSide::Prefill);
                        return;
                    }
                    false
                }
                _ => {
                    *room = prefill.of_side(PairSide::Prefill);
                    return;
                }
            };
            if stands {
                // The classes the prefill profile was shown stand in
                // `classes`, as a side's shadow reads them.
                std::mem::swap(&mut scratch.classes, &mut scratch.firsts);
                key = firsts_key;
                if scratch.retry.active {
                    std::mem::swap(&mut scratch.retry.classes, &mut scratch.retry.firsts);
                }
            } else {
                firsts = false;
                let places =
                    self.places_side(entry, prefill_index, PairSide::Prefill, &prefill_facts);
                if places {
                    prefill = self.placed_prefill::<false>(
                        (false, binding.shadow.is_some()),
                        binding,
                        (prefill_index, &prefill_profile),
                        &prefill_facts,
                        pool,
                        (prefills, pools.prefill_places),
                        run_cx,
                        Some(&mut prefill_full),
                        scratch,
                    );
                } else {
                    run_prefill_side(
                        prefill_profile,
                        prefill_index,
                        &prefill_facts,
                        pool,
                        prefills,
                        prefill_fold(),
                        run_cx,
                        scratch,
                        false,
                        self.set_turns[usize::from(prefill_index)],
                        &mut prefill,
                    );
                }
            }
        }
        scratch.among_first = firsts;
        let decode_placed = self.places_side(entry, decode_index, PairSide::Decode, &decode_facts);
        let decode_half = || {
            Half::new(
                decode_profile,
                decode_index,
                &decode_facts,
                decodes,
                decode_cx,
            )
            .placed_by_rule(decode_placed)
        };
        if let Decision::Shed(prefill_shed) = &prefill {
            if prefill_shed.reason != ShedReason::PolicyDeclined {
                let first = prefill_index;
                let sides = [
                    Half::new(prefill_profile, first, &prefill_facts, prefills, cx)
                        .placed_by_rule(placed),
                    decode_half(),
                ];
                let takes = Half::new(prefill_profile, first, &prefill_facts, prefills, run_cx);
                if takes.waits_among(&scratch.classes) {
                    let limit = HasCapacity.name();
                    *room = shed(reason_of(limit), limit, prefill_shed.trace)
                        .of_side(PairSide::Prefill);
                    return;
                }
                let steers = vetoed == AllVetoed::Steer;
                if let Some(step) =
                    vetoed::paired::<false>(sides, &pools.table, steers, pool, scratch)
                {
                    prefill = step;
                } else {
                    let says = vetoed == AllVetoed::Shed;
                    let all = &scratch.firsts;
                    let pairs = |c: &Candidate| classed(all, c.pair_class);
                    let any_pairs = prefills.iter().any(pairs);
                    let unlifted =
                        |c: &Candidate| lifted_run.is_none() || sides[0].but_for_the_limit(c);
                    let (mut routable, mut pair_stands) = (0usize, false);
                    // Routable prefills' classes overwrite the classes with an open partner, which
                    // nothing below reads.
                    scratch.classes.clear();
                    for c in takes.places().filter(|c| takes.but_for_the_limit(c)) {
                        routable += 1;
                        if c.pair_class != 0 {
                            scratch.classes.push(c.pair_class);
                        }
                        pair_stands = pair_stands || (pairs(c) && unlifted(c));
                    }
                    scratch.classes.sort_unstable();
                    scratch.classes.dedup();
                    let judged = || {
                        if pair_stands {
                            (sides[1].count(sides[1].places()), ShedOver::Decodes)
                        } else {
                            let paired = sides[0].places().filter(|&c| pairs(c));
                            (sides[0].count(paired), ShedOver::Prefills)
                        }
                    };
                    let side = if pair_stands {
                        PairSide::Decode
                    } else if prefills.is_empty() || any_pairs {
                        PairSide::Prefill
                    } else {
                        PairSide::Decode
                    };
                    // Behind a part ([`PairPools::part`]) the gateway judges a wider list than this
                    // decision is handed, so no shed behind a part is made saturated by the count.
                    let part = pools.part;
                    let asked = (says && !part).then(&judged);
                    if let Some((Count::WhollyOver(_), over)) = asked {
                        let veto = NotOverloaded.name();
                        scratch.shed_over = Some(over);
                        let mut trace = prefill_shed.trace;
                        if over == ShedOver::Decodes {
                            trace.profile = decode_index;
                        }
                        *room = shed(reason_of(veto), veto, trace).of_side(side);
                        return;
                    }
                    let named = if routable == 0 {
                        let buf = &mut scratch.single;
                        Some(takes.emptied_limit_aside(buf).unwrap_or(NO_STAGE))
                    } else if scratch.classes.is_empty() {
                        Some(PARTNERED)
                    } else {
                        pools.table.listed(&mut scratch.classes, &mut scratch.marks);
                        let partners = Set::side(decodes, None, Some(&scratch.classes));
                        let buf = &mut scratch.decode;
                        filter(decode_profile, &decode_facts, decode_cx, buf, partners)
                            .filter(|&stage| stage != NO_STAGE)
                    };
                    let reason = named.map_or(prefill_shed.reason, reason_of);
                    let keep_veto = part && says;
                    if reason == ShedReason::Saturated && keep_veto && named.is_some() {
                        let (read, over) = if routable == 0 {
                            let paired = takes.places().filter(|&c| pairs(c));
                            (takes.count(paired), ShedOver::Prefills)
                        } else {
                            (sides[1].count(sides[1].places()), ShedOver::Decodes)
                        };
                        if let Count::WhollyOver(_) = read {
                            scratch.shed_over = Some(over);
                        }
                    }
                    if reason == ShedReason::Saturated && !keep_veto {
                        let stage = if part {
                            PARTNERED
                        } else {
                            let (read, over) = asked.unwrap_or_else(&judged);
                            sides[usize::from(over == ShedOver::Decodes)].refused_room(read)
                        };
                        *room =
                            shed(ShedReason::NoEndpoints, stage, prefill_shed.trace).of_side(side);
                        return;
                    }
                    if let Some(stage) = named {
                        let mut trace = prefill_shed.trace;
                        if reason == ShedReason::Saturated && routable > 0 {
                            trace.profile = decode_index;
                        }
                        *room = shed(reason, stage, trace).of_side(side);
                        return;
                    }
                    *room = prefill.of_side(side);
                    return;
                }
            }
        }
        let Decision::Pick(prefill_pick) = &prefill else {
            *room = prefill.of_side(PairSide::Prefill);
            return;
        };
        let defaulted = scratch.single.lifted != LiftedVeto::None;
        #[cfg(feature = "in-process")]
        if !defaulted && self.takes_turns[usize::from(prefill_index)] {
            if !placed && !scratch.single.turnless {
                scratch.single.turned = Some(prefill_index);
            }
            if cx.places.is_some() && scratch.single.turned.is_some() {
                scratch.prefill_key = prefill_set_key(&scratch.classes, cx.places, prefills.len());
            }
        }
        #[cfg(feature = "in-process")]
        if scratch.single.turned.is_some() && scratch.prefill_key == 0 {
            scratch.prefill_key = key;
        }
        #[cfg(not(feature = "in-process"))]
        let _ = key;
        let lift_placed = !defaulted && lifted_run.is_some() && {
            let shown = Set::side(prefills, None, Some(&scratch.classes));
            let buf = &mut scratch.single;
            vetoed::all_vetoed(prefill_profile, &prefill_facts, shown, cx, buf)
        };
        let named_decode = !defaulted && decode_cx.target_worker.is_some();
        let mut last_shed: Option<Shed> = None;
        let mut decode_full = false;
        for prefill_target in prefill_pick.targets.iter() {
            // A target's position is the host's; a row outside the slice
            // costs that target its turn, never the process.
            let Some(class) = prefills
                .get(prefill_target.position as usize)
                .map(|c| c.pair_class)
            else {
                continue;
            };
            let classes = pools.partners(&class, firsts);
            let partners = Set::side(decodes, Some(classes), None).ruled(vetoed);
            if defaulted {
                #[cfg(feature = "in-process")]
                let kept = (!decode_cx.excluded.is_empty())
                    .then(|| {
                        kept_turn(
                            false,
                            decode_index,
                            decode_profile,
                            decode_cx,
                            pools.partner_id(class, firsts),
                        )
                    })
                    .flatten();
                #[cfg(not(feature = "in-process"))]
                let kept = None;
                *room = vetoed::paired_decode_with::<false>(
                    &decode_half(),
                    classes,
                    pool,
                    &mut scratch.decode,
                    last_shed.is_some(),
                    kept,
                );
                #[cfg(feature = "in-process")]
                if scratch.decode.lifted == LiftedVeto::Overload
                    && !decode_placed
                    && !scratch.decode.turnless
                    && matches!(room, Decision::Pick(_))
                {
                    scratch.decode.turned = Some(decode_index);
                }
            } else if decode_placed {
                #[cfg(feature = "in-process")]
                if self.takes_turns[usize::from(decode_index)] {
                    scratch.decode.partners = pools.partner_id(class, firsts);
                }
                *room = self.placed_side::<true, false>(
                    binding,
                    decode_index,
                    &decode_profile,
                    &decode_facts,
                    pool,
                    partners,
                    pools.decode_places,
                    decode_cx,
                    binding.decode_shadow.is_some(),
                    Some(&mut decode_full),
                    scratch,
                );
            } else {
                // The partners carry the decode profile's fold, as
                // the prefill side carries its own. The side's pick
                // stands under the prefill's trace below, so it names
                // no best row of its own.
                let fold = self.row_tests[usize::from(decode_index)];
                run_profile_joined(
                    decode_profile,
                    decode_index,
                    &decode_facts,
                    pool,
                    partners.folded(fold),
                    decode_cx,
                    &mut scratch.decode,
                    self.set_turns[usize::from(decode_index)],
                    #[cfg(feature = "in-process")]
                    (&pools, class, firsts),
                    room,
                );
            }
            match &mut *room {
                Decision::Pick(paired) => {
                    // Every field of a pick is named here, with no rest: a field added later fails
                    // this build until the pair says whose value it keeps.
                    let Pick {
                        targets,
                        trace,
                        session_verdict,
                    } = paired;
                    let placed = prefill_pick.targets.placing();
                    targets.pair_under(prefill_target, *session_verdict, placed, canary);
                    let lifted = trace.lifted;
                    *trace = prefill_pick.trace;
                    trace.lifted = match lifted {
                        LiftedVeto::None if lift_placed => LiftedVeto::Overload,
                        lifted => lifted,
                    };
                    *session_verdict = prefill_pick.session_verdict;
                    // Where the pair formed on another prefill than the one claimed, the claim
                    // moves to it here, ahead of any dispatch.
                    if let SessionVerdict::Claimed(claimed) = prefill_pick.session_verdict {
                        if claimed != prefill_target.id {
                            let (key, paired) = (prefill_facts.session(), prefill_target.id);
                            let at = prefill_facts.now_micros;
                            *session_verdict = self.sessions.move_claim(key, claimed, paired, at);
                        }
                    }
                    if prefill_pick.session_verdict == SessionVerdict::Respill {
                        let (key, at) = (prefill_facts.session(), prefill_facts.now_micros);
                        self.sessions.respilled(key, prefill_target.id, at);
                    }
                    return;
                }
                Decision::Shed(shed) => {
                    last_shed = Some(*shed);
                    if named_decode {
                        break;
                    }
                }
                // A queue returns with the prefill side's claim standing.
                // No stage issues one today.
                Decision::Queue(_) => return,
            }
        }
        // No prefill paired: the claim the prefill side's run made is
        // withdrawn, and the key's next request is placed again.
        if let SessionVerdict::Claimed(claimed) = prefill_pick.session_verdict {
            let (key, at) = (prefill_facts.session(), prefill_facts.now_micros);
            self.sessions.move_claim(key, claimed, WorkerId(0), at);
        }
        #[cfg(feature = "in-process")]
        scratch.set_decode_turn(None);
        *room = match last_shed {
            Some(last) if named_decode => target_missed(Decision::Shed(last)),
            Some(last) => Decision::Shed(last),
            None => shed(ShedReason::NoEndpoints, PARTNERS, prefill_pick.trace),
        }
        .of_side(PairSide::Decode);
    }

    /// Whether some binding's pair may be asked by its draw: what a pair's
    /// decision asks first, at one load ([`Self::pair_drawn_for`] asks the
    /// rest of the request's own binding).
    #[cfg(feature = "in-process")]
    pub(crate) const fn pairs_drawn(&self) -> bool {
        self.pairs_drawn
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pairs_drawn_over(
        &self,
        rests: bool,
        rows: [usize; 2],
        facts: &RequestFacts<'_>,
        cx: &Constraints<'_>,
        classes: &PartnerClasses,
    ) -> bool {
        self.pairs_drawn_in[usize::from(rests)]
            && rows[0] >= WRITTEN_PAIR_FROM
            && rows[1] >= WRITTEN_PAIR_FROM
            && !states_more_than_its_lists(facts, cx)
            && classes.one_pair_over(rows[0], rows[1])
    }

    /// Asked before a record is written; answers the two profiles for the `PASS` kind alone.
    #[cfg(feature = "in-process")]
    pub(crate) fn pair_drawn_for<const PASS: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: [usize; 2],
        cx: &Constraints<'_>,
    ) -> Option<PairDrawn<PASS>> {
        if states_more_than_its_lists(facts, cx) {
            return None;
        }
        let entry = self.pair_entry_of(facts)?;
        let kind = if PASS {
            DrawnPair::ItsPass
        } else {
            DrawnPair::Two
        };
        if entry.pair_drawn != kind {
            return None;
        }
        let binding = &entry.binding;
        let decode_index = binding.decode_profile.unwrap_or(binding.profile);
        for (index, rows) in [(binding.profile, rows[0]), (decode_index, rows[1])] {
            let at = usize::from(index);
            if rows < WRITTEN_PAIR_FROM
                || (self.marks[at].first() & (Marks::ENGINES | Marks::OWNS) != 0
                    && !pool.engines.is_empty())
            {
                return None;
            }
        }
        if self
            .weighing_lift(binding.profile, entry.vetoed, cx)
            .is_some()
        {
            return None;
        }
        Some(PairDrawn {
            profiles: [binding.profile, decode_index],
        })
    }

    /// Read `room` only on success; otherwise the whole pass rewrites it.
    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair's inputs, both sides, the host's sets, scratch and both outputs"
    )]
    #[inline(never)]
    pub(crate) fn decide_pair_drawn<'a, const PASS: bool>(
        &self,
        drawn: PairDrawn<PASS>,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        prefills: DrawnSide<'_>,
        decodes: DrawnSide<'_>,
        refused_places: impl FnOnce() -> (Option<&'a dyn RefusedPlaces>, Option<&'a dyn RefusedPlaces>),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
        room: &mut Decision,
        fallback: &mut PairFallback,
    ) -> bool {
        let PairDrawn {
            profiles: [prefill_index, decode_index],
        } = drawn;
        let tests_gate = |index: u16, phase| {
            self.row_tests[usize::from(index)].is_some_and(|tests| {
                tests.with(RowTests::held_by_a_pass(Phase::Single))
                    == tests.with(RowTests::held_by_a_pass(phase))
            })
        };
        let tests_capacity = tests_gate(prefill_index, Phase::Prefill);
        let tests_room = tests_gate(decode_index, Phase::Decode);
        let (prefill_set, decode_set) = if !PASS && (tests_capacity || tests_room) {
            refused_places()
        } else {
            (None, None)
        };
        let prefill_set = prefill_set
            .filter(|_| tests_capacity)
            .and_then(|set| set.with_open_count(prefills.0.len()));
        let decode_set = decode_set
            .filter(|_| tests_room)
            .and_then(|set| set.with_open_count(decodes.0.len()));
        scratch.shed_over = None;
        scratch.retry.active = false;
        scratch.set_decode_turn(None);
        scratch.single.no_lift();
        let mut side_facts = *facts;
        side_facts.phase = Phase::Prefill;
        side_facts.named = None;
        side_facts.signal_cells = None;
        side_facts.decode_ring_positions = None;
        let mut prefill_room = undecided();
        let Some(prefill_pick) = run_side_drawn_written::<PASS, PASS>(
            self,
            (prefill_index, tests_capacity),
            &side_facts,
            pool,
            (prefills.0, &mut *prefills.1, &mut *prefills.2),
            prefill_set,
            cx,
            &mut scratch.single,
            &mut prefill_room,
            fallback,
        ) else {
            return false;
        };
        let Some(prefill_target) = prefill_pick.targets.first() else {
            return false;
        };
        side_facts.phase = Phase::Decode;
        side_facts.seed = Draw::new(facts.seed).next_u64();
        side_facts.ring_positions = facts.decode_ring_positions.unwrap_or(facts.ring_positions);
        let Some(paired) = run_side_drawn_written::<PASS, false>(
            self,
            (decode_index, tests_room),
            &side_facts,
            pool,
            decodes,
            decode_set,
            cx,
            &mut scratch.decode,
            room,
            fallback,
        ) else {
            return false;
        };
        let Pick {
            targets,
            trace,
            session_verdict,
        } = paired;
        let placed = prefill_pick.targets.placing();
        // No binding that names a canary is asked by its draw.
        targets.pair_under(prefill_target, *session_verdict, placed, false);
        let lifted = trace.lifted;
        *trace = prefill_pick.trace;
        trace.lifted = lifted;
        *session_verdict = prefill_pick.session_verdict;
        if self.takes_turns[usize::from(prefill_index)] && !scratch.single.turnless {
            let class = prefills.1[prefill_target.position as usize].pair_class;
            scratch.single.turned = (class != 0).then_some(prefill_index);
            scratch.prefill_key = prefill_classes_key(&[class]);
        }
        if self.takes_turns[usize::from(decode_index)] && !scratch.decode.turnless {
            scratch.set_decode_turn(Some(DecodeOrigin {
                profile: decode_index,
                among_first: false,
            }));
        }
        true
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn decide_over_an_empty_list(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        prefills: bool,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let none = PoolFacts {
            generation: pool.generation,
            ..PoolFacts::default()
        };
        let mut decision = self.decide_pair(facts, &none, PairPools::default(), cx, cx, scratch);
        if let Decision::Shed(shed) = &mut decision {
            if shed.side.is_some() && prefills {
                shed.side = Some(PairSide::Decode);
            }
        }
        decision
    }

    pub(crate) fn weighs(&self, index: u16) -> bool {
        let marks = self.marks.get(usize::from(index));
        marks.is_some_and(|marks| marks.weighs())
    }

    /// The veto would move a session off the prefill holding its prefix each time it crosses a
    /// threshold, so a weighing profile places among prefills over their thresholds too.
    fn weighing_lift<'a>(
        &self,
        index: u16,
        rule: AllVetoed,
        cx: &Constraints<'a>,
    ) -> Option<Constraints<'a>> {
        let weighs = rule == AllVetoed::Steer && self.weighs(index);
        if !weighs {
            return None;
        }
        Some(Constraints {
            overload_lifted: true,
            ..*cx
        })
    }

    /// `prefill`'s position is a hint: the prefill is found by id, and where two rows carry the id,
    /// a matching position selects that row over the first.
    #[expect(
        clippy::too_many_arguments,
        reason = "the request and the pair's pools, beside the pair the call is held by"
    )]
    pub fn decide_decode(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        prefill: (WorkerId, u32),
        first_decode: Option<(WorkerId, u16)>,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let held = (prefill, first_decode, FollowsBy::Request);
        self.decode_again(facts, pool, pools, held, decode_cx, scratch)
    }

    /// [`Self::decide_decode`] for a caller that holds the seed of its pair's first decision
    /// ([`Trace::seed`]): `first_seed`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the decode entry's inputs, beside the first decision's seed"
    )]
    pub fn decide_decode_held(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        prefill: (WorkerId, u32),
        first_decode: Option<(WorkerId, u16)>,
        first_seed: u64,
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let held = (prefill, first_decode, FollowsBy::Seed(first_seed));
        self.decode_again(facts, pool, pools, held, decode_cx, scratch)
    }

    #[inline]
    pub(crate) fn decode_again(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        (prefill, first_decode, follows): ((WorkerId, u32), Option<(WorkerId, u16)>, FollowsBy),
        decode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        scratch.decode.reset_exclusions();
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        if carries_a_column(facts) {
            return shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
        }
        let Some((decodes, mut decode_facts)) = pools.side(PairSide::Decode, facts) else {
            return shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
        };
        let entry = self.pair_entry_of(facts);
        let entry = entry.or_else(|| self.pair_first_taker(facts.model));
        scratch.found = entry.and_then(|entry| entry.sides);
        let Some(entry) = entry else {
            return shed(ShedReason::PolicyDeclined, BINDING, bare);
        };
        let binding = &entry.binding;
        let canary = entry.canary.as_ref();
        let canary = match follows {
            #[cfg(feature = "in-process")]
            FollowsBy::Pair(under) => canary.filter(|_| under),
            FollowsBy::Seed(seed) => canary.filter(|canary| canary.takes_again(facts, Some(seed))),
            FollowsBy::Request => canary.filter(|canary| canary.takes_again(facts, None)),
        };
        let index = canary.map_or_else(|| live_sides(binding), |canary| canary.sides())[1];
        let Some(profile) = self.planned(index) else {
            return shed(ShedReason::PolicyDeclined, BINDING, bare);
        };
        // The held prefill is looked for before any constraint is read: a
        // call whose prefill left the lists says so, whatever it states.
        let Some(prefill) = prefill_row(pools.prefills, prefill) else {
            let under = Trace {
                profile: index,
                ..bare
            };
            return shed(ShedReason::NoEndpoints, PREFILL_GONE, under).of_side(PairSide::Prefill);
        };
        let shown = self.marks[usize::from(index)].scoped();
        if shown && !decode_cx.stalled.is_empty() {
            return rows_not_written(bare, index);
        }
        if counts_no_place(decode_cx) {
            return number_not_counted(bare, index);
        }
        debug_assert_held(entry.labels, decodes, decode_cx);
        decode_facts.seed = facts.seed;
        let _opened = shown.then(|| profile.open(&decode_facts, decodes, pool));
        debug_assert!(
            pools.first.within(&pools.table).is_ok(),
            "the first partners do not stand within the pair table: {:?}",
            pools.first.within(&pools.table)
        );
        let class = prefill.pair_class;
        let first = pools.first.of(class);
        let firsts = !first.is_empty() && {
            let hard = || profile.hard_filters();
            let open = |among: &[u32], facts: &RequestFacts<'_>, cx: &Constraints<'_>| {
                let kept = |d: &Candidate| hard().all(|f| f.keep(facts, d, cx));
                places::rows(decodes, decode_cx).any(|d| classed(among, d.pair_class) && kept(d))
            };
            let all = RequestFacts {
                tried: &[],
                ..decode_facts
            };
            let pass = Constraints {
                overload_lifted: true,
                ..*decode_cx
            };
            open(first, &decode_facts, decode_cx)
                || (!open(pools.table.of(&class), &decode_facts, decode_cx)
                    && open(first, &all, &pass))
        };
        scratch.among_first = firsts;
        let partners = pools.partners(&class, firsts);
        let partners = Set::side(decodes, Some(partners), None).ruled(entry.vetoed);
        let placed = self.places_side(entry, index, PairSide::Decode, &decode_facts);
        let mut decision = if placed {
            // The rule's run reads no `first_decode`: a session's first decision claimed its decode
            // in the session table, and the key's pin answers this call.
            self.placed_side::<true, false>(
                binding,
                index,
                &profile,
                &decode_facts,
                pool,
                partners,
                pools.decode_places,
                decode_cx,
                binding.decode_shadow.is_some(),
                None,
                scratch,
            )
        } else {
            undecided()
        };
        if !placed {
            let fold = self.row_tests[usize::from(index)];
            run_side::<false, true>(
                profile,
                index,
                &decode_facts,
                pool,
                partners.folded(fold),
                decode_cx,
                &mut scratch.decode,
                first_decode.filter(|_| keeps_its_first(profile)),
                false,
                &mut decision,
            );
        }
        if let Decision::Pick(pick) = &mut decision {
            let decode = std::mem::take(&mut pick.session_verdict);
            pick.targets.pair_under(
                &target_of(prefill),
                decode,
                Placing::Stages as u8,
                canary.is_some(),
            );
            return decision;
        }
        if decode_cx.target_worker.is_some() {
            decision = target_missed(decision);
        }
        decision.of_side(PairSide::Decode)
    }
}
