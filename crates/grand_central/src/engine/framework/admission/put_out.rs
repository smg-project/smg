//! The placed requests that an arrival may put out: what one admission's
//! load limits keep of them for one model, under queues of its scheduler
//! that state the right (`can_preempt`).
//!
//! A request is listed where it is placed, by its host's word, as far as
//! its own queue's word reaches (`preemptible`, [`QueuePreemptible`]): a queue that
//! says `never`, or says nothing, has none of its requests listed. A
//! listed request leaves the list at the first byte of its answer, at the
//! end of its placement, or where an arrival puts it out. Under `always`
//! it can stay listed past its first byte while its host keeps watching.
//! One atomic word holds which ([`Mark`]): each side takes it by one
//! compare-and-swap from the word it read, so exactly one wins, and a
//! request that was put out is never un-marked.
//!
//! A request that is put out ahead of its first byte is put back: its
//! host stops it, and it waits again, first among the waiting requests of
//! its queue ([`Listed::back`]). One that is put out
//! behind its first byte ends.
//!
//! A controller lists the lease of a request that a host placed by its
//! answer, where it hears the request's send ([`List::list_named`]). It
//! hears no word of that host's wait, and no first byte. So an arrival
//! that takes such an entry's mark only names the lease, and the entry
//! leaves the list at the lease's end. Such an entry reads `always` as
//! `before_first_byte`: its host decides by its own first byte.
//!
//! The list stands off the lock of the file of tickets, in shards of its
//! own. A listing takes one shard's lock. Leaving the list takes none: the
//! entry stays where it stands, its mark ended, until a listing or the
//! upkeep's pass drops it ([`List::list`], [`List::sweep`]).
//!
//! A request that was put out leaves its room to its order of tickets at
//! the end of its placement, once ([`List::ended`]). A room that no ticket
//! took in that call is owed, and the upkeep's pass hands it on
//! ([`List::owe`]).
//!
//! An admission whose entries state no right keeps no list.

use std::{
    cmp::Reverse,
    sync::{
        atomic::{
            AtomicI32, AtomicU32, AtomicU64, AtomicU8,
            Ordering::{AcqRel, Acquire, Relaxed},
        },
        Arc, OnceLock, Weak,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

use parking_lot::Mutex;

use super::{
    booked::{Booked, Left, Under},
    BandEntries, LoadLimitRule, LoadLimits, Part, WAITS,
};
use crate::document::spec::QueuePreemptible;

/// How many locks a list stands under: a listing takes the one of its
/// turn, so listings that come together take different ones.
const SHARDS: usize = 16;

/// The classes a list keeps its requests in: one for each entry, the
/// lowest first. A request is listed in the class of the entry that names
/// its band, where that entry lets its requests be put out. A band that no
/// entry names is of a queue that states no such word: no request of it is
/// listed, so the runs of bands between the entries keep no class.
const CLASSES: usize = BandEntries::MOST;

/// The most listed requests that one arrival looks at.
pub(crate) const REACH: usize = 32;

/// The most load limits an admission states: one lack is kept for each.
pub(crate) const RULES: usize = 4;

/// The mark of a listed request whose host waits, and whose answer has
/// sent no byte: it may be put out, and is then put back.
const TAKEN: u8 = 0;
/// The mark of a listed request whose answer's first byte went, under a
/// queue that says `always`: it may still be put out, and then ends. The
/// two marks of a request that may still be put out are the two lowest:
/// one compare reads either ([`Mark::stands`]), and a request that sent
/// nothing sorts ahead of one that sent a byte ([`List::put_out`]).
const SENT: u8 = 1;
/// The mark of a request that an arrival put out ahead of its first byte.
const PUT_OUT: u8 = 2;
/// The host committed to the answer or to work it cannot take back.
const COMMITTED: u8 = 3;
/// The mark of a request that ended ahead of both.
const ENDED: u8 = 4;
/// The mark of a request that an arrival put out ahead of its first byte,
/// behind the end of its placement: its room went to its order, or is
/// owed to it. One request put out hands one room on, once.
const HANDED: u8 = 5;
/// The mark of a request that an arrival put out behind its first byte.
const CUT: u8 = 6;
/// [`HANDED`] for a request that an arrival put out behind its first byte.
const CUT_HANDED: u8 = 7;

/// The mark of one placed request that may be put out, and what wakes its
/// host's wait. A listed request keeps one ([`Listed`]). A request that a
/// host placed by its controller's answer keeps one on no list: its
/// controller lists the request's lease, and the frame that names that
/// lease takes the mark ([`Self::put_out`]).
#[derive(Debug)]
pub(crate) struct Mark {
    /// [`TAKEN`] while the request may be put out and has sent no byte,
    /// [`SENT`] behind its first byte where it may still be put out, then
    /// how that ended.
    word: AtomicU8,
    /// What wakes the host's wait where the request is put out.
    waker: Mutex<Option<Waker>>,
}

impl Mark {
    /// The mark of a request that may be put out.
    pub(crate) fn new() -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            waker: Mutex::new(None),
        }
    }

    /// [`Self::new`] with `waker` laid ahead of any wait: the mark of a
    /// lease that a controller lists ([`List::list_named`]). No host polls
    /// such a mark, so its waker stands from the listing on, and the
    /// arrival that names the lease wakes it.
    #[cfg(feature = "controller")]
    fn waking(waker: Waker) -> Self {
        Self {
            word: AtomicU8::new(TAKEN),
            waker: Mutex::new(Some(waker)),
        }
    }

    /// Whether an arrival put the request out, ahead of its first byte or
    /// behind it.
    fn was_put_out(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | HANDED | CUT | CUT_HANDED)
    }

    /// Whether an arrival put the request out ahead of its first byte: no
    /// byte of its answer goes, and its host puts it back.
    fn sent_none(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | HANDED)
    }

    /// Whether the request may still be put out.
    fn stands(&self) -> bool {
        self.word.load(Relaxed) <= SENT
    }

    /// Takes the mark from `from` to `to`, by one compare-and-swap: whether
    /// this call took it.
    fn turn(&self, from: u8, to: u8) -> bool {
        let taken = self.word.compare_exchange(from, to, AcqRel, Acquire);
        taken.is_ok()
    }

    /// Takes the mark to `to` where the request sent no byte and may still
    /// be put out: whether this call took it.
    fn take(&self, to: u8) -> bool {
        self.turn(TAKEN, to)
    }

    /// Ends the mark of a request that may still be put out: whether this
    /// call took it. One load for a request that may not, as one whose
    /// listing ended at its first byte. A first byte or a put-out that
    /// takes the mark between the load and the swap is read, and the swap
    /// is tried from that word where the request still stands.
    fn end(&self) -> bool {
        let mut word = self.word.load(Acquire);
        while word <= SENT {
            match self.word.compare_exchange(word, ENDED, AcqRel, Acquire) {
                Ok(_) => return true,
                Err(now) => word = now,
            }
        }
        false
    }

    /// Whether the request stands put out with its placement still to end:
    /// no room was handed on for it yet.
    fn unhanded(&self) -> bool {
        matches!(self.word.load(Acquire), PUT_OUT | CUT)
    }

    /// Takes the mark of a request that an arrival put out to the word of
    /// a room handed on, by one compare-and-swap: whether this call took
    /// it ([`List::ended`]). One load for a request that nobody put out.
    fn hands(&self) -> bool {
        match self.word.load(Acquire) {
            PUT_OUT => self.turn(PUT_OUT, HANDED),
            CUT => self.turn(CUT, CUT_HANDED),
            _ => false,
        }
    }

    /// The host's wait: ready where the request was put out. Any other
    /// wait leaves `cx`'s waker with the request, and the call that puts
    /// it out wakes it. The mark is read again under the waker's lock: a
    /// put-out that took the mark ahead of that read is seen there, and
    /// one behind it finds the waker.
    pub(crate) fn poll_put_out(&self, cx: &mut Context<'_>) -> Poll<()> {
        if self.was_put_out() {
            return Poll::Ready(());
        }
        let mut waker = self.waker.lock();
        if self.was_put_out() {
            return Poll::Ready(());
        }
        if !waker
            .as_ref()
            .is_some_and(|kept| kept.will_wake(cx.waker()))
        {
            *waker = Some(cx.waker().clone());
        }
        Poll::Pending
    }

    /// Wakes the host's wait, behind the mark.
    fn wake(&self) {
        let waker = self.waker.lock().take();
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// The request is named to be put out: its controller's frame names
    /// its lease. Whether this call took the mark, and woke the host's
    /// wait. It does not where the request's first byte went, where the
    /// request ended, or where a frame named it before.
    #[cfg(feature = "follower")]
    pub(crate) fn put_out(&self) -> bool {
        let took = self.take(PUT_OUT);
        if took {
            self.wake();
        }
        took
    }

    /// The first byte of the request's answer goes: whether it may go, as
    /// a listed request reads it ([`List::first_byte`]).
    #[cfg(feature = "follower")]
    pub(crate) fn first_byte(&self) -> bool {
        self.take(COMMITTED) || !self.was_put_out()
    }

    /// The host's wait is let go: whether the request stands put out, as a
    /// listed request reads it ([`List::let_go`]). The link of a host ends
    /// the mark so too, where the request's lease ends there: a frame that
    /// names the lease behind that end takes nothing.
    #[cfg(feature = "follower")]
    pub(crate) fn ended(&self) -> bool {
        !self.take(ENDED) && self.unhanded()
    }
}

/// What a listed request keeps of its first decision, for the ticket that
/// its put-back files ([`Listed::back`]): the seed of its placing call, how
/// long it waited on a ticket before it was placed, and the count of held
/// blocks that its first call stated
/// ([`RequestFacts::held_blocks`](crate::engine::view::RequestFacts::held_blocks)).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Carried {
    pub(crate) seed: u64,
    pub(crate) waited: Duration,
    pub(crate) held_blocks: u16,
    /// The number of the document that issued the ticket the request
    /// waited on before it was placed: that document's limits charged the
    /// request, and the ticket of its put-back states the same one. None
    /// for a request that passed with no ticket: the document that lent
    /// the load limits that list it charged it.
    pub(crate) under: Option<u64>,
}

/// One listed request: its band, its part and its mark.
#[derive(Debug)]
pub(crate) struct Listed {
    /// The request's mark. Whoever takes it off a word of a request that
    /// may still be put out lessens the count of the request's class.
    mark: Mark,
    band: i32,
    part: Part,
    pools: u8,
    /// Its class and its shard: where its count stands.
    class: u8,
    shard: u8,
    /// Whether it stays listed behind its first byte: its queue says
    /// `always`, and its host's own engine listed it.
    always: bool,
    /// Its turn among the list's listings: the higher was placed later.
    turn: u64,
    /// What its put-back's ticket reads of its first decision.
    carried: Carried,
    /// The ticket that its put-back filed, by the ticket's number and its
    /// longest wait in microseconds: written once, at the first word of
    /// its host's wait behind the put-out ([`Self::back`]). `None` inside
    /// where no ticket could be filed.
    back: OnceLock<Option<(u64, u32)>>,
    /// Which came first of two words of a request that an arrival put out
    /// ahead of its first byte: the filing of the ticket of its put-back
    /// ([`Self::asks`]), or a good end of the run that was put out
    /// ([`Self::trues`], [`Self::uncounted`]). [`UNASKED`] until either.
    charge: AtomicU8,
    /// The tokens that the request's decision charged as cached, by an
    /// estimate: written by a good end that states no count, ahead of its
    /// word ([`Self::uncounted`]), for a ticket that is filed behind it.
    estimated: AtomicU32,
    /// For a lease that a controller listed ([`List::list_named`]): the
    /// band of the arrival that named it, written where it is named, and
    /// [`UNNAMED`] until then. Such a request is not counted there. Its
    /// host may send a byte first, so its controller counts it where the
    /// lease ends with none ([`LoadLimits::count_put_out`]). `None` for a
    /// request that its host's own engine listed.
    named: Option<AtomicI32>,
}

/// What the entry of a lease that a controller listed keeps for the band
/// of its arrival until an arrival names it ([`List::put_out`]). No arrival
/// bears this band and names a request: no band lies under it.
const UNNAMED: i32 = i32::MIN;

/// The word of a listed request's charge ([`Listed::charge`]) while no
/// ticket of a put-back stands filed for it, and no good end trued it up.
const UNASKED: u8 = 0;
/// The ticket was filed first: the request keeps its charge for its second
/// run.
const ASKED: u8 = 1;
/// A good end trued the charge up first: a second run takes no word of a
/// charge.
const TRUED: u8 = 2;
/// A good end that states no count came first. It settled as any such end,
/// which moves nothing: a ticket filed behind it keeps the charge, with the
/// part of it that was charged as cached ([`Listed::estimated`]).
const UNCOUNTED: u8 = 3;

impl Listed {
    /// The pools its part books.
    pub(crate) const fn pools(&self) -> u8 {
        self.pools
    }

    /// Its part, as it stood booked where the request was listed.
    pub(crate) const fn part(&self) -> Part {
        self.part
    }

    /// What its put-back's ticket reads of its first decision.
    pub(crate) const fn carried(&self) -> Carried {
        self.carried
    }

    /// Whether an arrival put the request out ahead of its first byte: no
    /// byte of its answer goes, and its host puts it back
    /// ([`Self::back`]). `false` for one that was put out behind its first
    /// byte: that one ends.
    pub(crate) fn sent_none(&self) -> bool {
        self.mark.sent_none()
    }

    /// The ticket of the request's put-back, by its number and its longest
    /// wait in microseconds: `file` files it at the first ask, and every
    /// later ask reads that one. `None` where `file` could file none. Two
    /// asks at once wait for one filing.
    pub(crate) fn back(&self, file: impl FnOnce() -> Option<(u64, u32)>) -> Option<(u64, u32)> {
        *self.back.get_or_init(file)
    }

    /// The number of the ticket that the request's put-back filed, where
    /// its host asked for one and one was filed.
    pub(crate) fn backed(&self) -> Option<u64> {
        let filed = self.back.get().copied().flatten();
        filed.map(|(id, _)| id)
    }

    /// The ticket of the request's put-back stands filed: what the request
    /// keeps of its charge for its second run, whose end trues it up.
    /// `None` where a good end of the run that was put out trued the
    /// charge up first ([`Self::trues`]): the ticket then says so, and its
    /// turn takes no word of a charge, so no end settles one charge twice.
    /// Else the tokens that the ticket keeps as charged as cached: those
    /// that a good end with no count left charged so
    /// ([`Self::uncounted`]), and none where this word came first, since
    /// the end of the run that was put out then moves that part.
    ///
    /// A put-back that files no ticket says no word here: its charge is
    /// left to the end of the run that was put out. One compare-and-swap
    /// decides between the words, so exactly one of them comes first.
    pub(crate) fn asks(&self) -> Option<u32> {
        let first = self
            .charge
            .compare_exchange(UNASKED, ASKED, AcqRel, Acquire);
        match first {
            Ok(_) | Err(ASKED) => Some(0),
            Err(TRUED) => None,
            Err(_) => Some(self.estimated.load(Relaxed)),
        }
    }

    /// A good end of the run that an arrival put out is told, and states a
    /// count: whether it trues the request's charge up. `false` where the
    /// ticket of the put-back was filed first ([`Self::asks`]): the request
    /// keeps its charge, and the end of its second run trues it up.
    pub(crate) fn trues(&self) -> bool {
        let first = self
            .charge
            .compare_exchange(UNASKED, TRUED, AcqRel, Acquire);
        first.map_or_else(|stood| stood == TRUED, |_| true)
    }

    /// A good end of the run that an arrival put out is told, and states
    /// no count: whether it settles as any such end, which moves nothing.
    /// `cached` are the tokens that the request's decision charged as
    /// cached. A ticket that is filed behind this word keeps them
    /// ([`Self::asks`]), so the second run's end corrects each input
    /// budget by what was charged. The part is written ahead of the word:
    /// a filing that reads the word reads the part. `false` where the
    /// ticket was filed first: it keeps no such part, and this end ends
    /// the charge untrued, which moves the part to the uncached budget.
    pub(crate) fn uncounted(&self, cached: u32) -> bool {
        self.estimated.store(cached, Relaxed);
        let first = self
            .charge
            .compare_exchange(UNASKED, UNCOUNTED, AcqRel, Acquire);
        first.map_or_else(|stood| stood != ASKED, |_| true)
    }

    /// The request's band.
    pub(crate) const fn band(&self) -> i32 {
        self.band
    }

    /// The band of the arrival that named the lease, for a lease that a
    /// controller listed: read behind the mark ([`List::ended`]). One
    /// arrival names a lease, so the band is that arrival's.
    #[cfg(feature = "controller")]
    pub(crate) fn named_by(&self) -> Option<i32> {
        let by = self.named.as_ref()?.load(Relaxed);
        (by != UNNAMED).then_some(by)
    }

    /// Whether the request may still be put out.
    fn stands(&self) -> bool {
        self.mark.stands()
    }

    /// Takes the mark to `to` where the request may still be put out:
    /// whether this call took it.
    fn take(&self, to: u8) -> bool {
        self.mark.take(to)
    }

    /// The host's wait ([`Mark::poll_put_out`]).
    pub(crate) fn poll_put_out(&self, cx: &mut Context<'_>) -> Poll<()> {
        self.mark.poll_put_out(cx)
    }

    /// Wakes the host's wait, behind the mark.
    fn wake(&self) {
        self.mark.wake();
    }
}

/// What a controller keeps of a lease whose request an arrival may put out,
/// under the lease's number
/// ([`Admitted::keep_out`](super::Admitted::keep_out)). A controller hears
/// no word of a host's wait. So it lists the lease of every such request
/// where it hears the request's send, and names that lease to its gateway
/// where an arrival puts the request out.
#[cfg(feature = "controller")]
#[derive(Debug)]
pub(crate) enum OfLease {
    /// From the lease's filing to the word of its send: the request as the
    /// admission step passed it. It holds the load limits whose list takes
    /// the request, its part with the pools that part books, and its band.
    Offered {
        room: Arc<LoadLimits>,
        part: Part,
        pools: u8,
        band: i32,
    },
    /// From the word of its send to the lease's end: the request's entry
    /// on the list of those load limits.
    Listed {
        room: Arc<LoadLimits>,
        listed: Arc<Listed>,
    },
}

/// One shard of a list: the requests of each class in the order of their
/// listing, and how many of each class may still be put out. An arrival
/// reads the counts with no lock.
#[derive(Debug, Default)]
#[repr(align(64))]
struct Shard {
    live: [AtomicU32; CLASSES],
    listed: Mutex<[Vec<Arc<Listed>>; CLASSES]>,
}

/// The requests of one admission and one model that may be put out.
#[derive(Debug)]
pub(crate) struct List {
    /// The entries' bands, the lowest entry first, each with how far a
    /// put-out reaches into its requests (its queue's `preemptible`), and
    /// how many they are: the bounds of the classes.
    ranges: [(i32, i32, QueuePreemptible); BandEntries::MOST],
    stated: usize,
    /// A request of a band under it may be put out, as far as its own
    /// entry's word reaches: the highest of the lowest bands of the entries
    /// that state the right.
    over: i32,
    /// How many requests were listed so far: the next one's turn.
    listings: AtomicU64,
    /// The rooms of requests put out that are owed to the order: one for
    /// each whose host let the wait go where no ticket took the room in
    /// that call ([`Self::owe`]).
    owed: AtomicU32,
    shards: [Shard; SHARDS],
    /// The load limits that keep the list, for a caller that holds them by
    /// reference alone.
    room: Weak<LoadLimits>,
    /// The model the load limits are of: its order of tickets takes the
    /// room of a request put out.
    model: Box<str>,
}

impl List {
    /// The list of the load limits `room`, of `model`, under `entries`:
    /// `None` where no entry states the right.
    ///
    /// Out of line, and boxed here: the list is large and its shards are
    /// aligned. Made in line, it sizes and aligns the frame of the function
    /// that finds a request's load limits, for every request of every
    /// document.
    #[cold]
    #[inline(never)]
    pub(super) fn of(
        entries: &BandEntries,
        model: &str,
        room: &Weak<LoadLimits>,
    ) -> Option<Box<Self>> {
        let over = entries.right_over()?;
        let (ranges, stated) = entries.ranges();
        Some(Box::new(Self {
            ranges,
            stated,
            over,
            listings: AtomicU64::new(0),
            owed: AtomicU32::new(0),
            shards: Default::default(),
            room: Weak::clone(room),
            model: model.into(),
        }))
    }

    /// The model the list is of.
    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    /// The entry that names `band`: its place among the entries, the
    /// lowest first, which is the class of its requests, and how far a
    /// put-out reaches into them. `None` for a band that no entry names:
    /// it is of a queue that states no word of it, and no request of it is
    /// put out.
    fn entry_of(&self, band: i32) -> Option<(usize, QueuePreemptible)> {
        let stated = self.ranges.iter().take(self.stated);
        for (class, &(lowest, highest, reach)) in stated.enumerate() {
            if band < lowest {
                break;
            }
            if band <= highest {
                return Some((class, reach));
            }
        }
        None
    }

    /// How many entries lie wholly under `floor`, the lowest band of an
    /// entry. Their classes, which are the first ones, hold every request
    /// that an arrival of that entry may put out. The class of an entry
    /// that lets none of its requests be put out stays empty.
    fn under(&self, floor: i32) -> usize {
        let stated = self.ranges.iter().take(self.stated);
        stated
            .take_while(|&&(_, highest, _)| highest < floor)
            .count()
    }

    /// Whether a request of `band` may be put out: an entry that states
    /// the right lies wholly over it, and its own entry lets its requests
    /// be put out.
    pub(crate) fn holds(&self, band: i32) -> bool {
        let reaches = |(_, reach)| reach != QueuePreemptible::Never;
        band < self.over && self.entry_of(band).is_some_and(reaches)
    }

    /// Lists a placed request of `band`, whose part `part` books the pools
    /// `pools`: `None` for a band that lies under no entry with the right,
    /// and for one whose own entry lets none of its requests be put out.
    /// `carried` is what the request's put-back reads of its first
    /// decision.
    ///
    /// The listing takes the lock of its turn's shard. Where the ended
    /// entries of its class outnumber the live ones there, it drops them
    /// first: behind a listing a class of a shard holds no more ended
    /// entries than live ones.
    pub(crate) fn list(
        &self,
        part: Part,
        pools: u8,
        band: i32,
        carried: Carried,
    ) -> Option<Arc<Listed>> {
        self.list_as(part, pools, band, Mark::new(), Some(carried))
    }

    /// [`Self::list`] for the lease of a request that a controller placed,
    /// where that controller hears the request's send. No host waits on
    /// such an entry: `waker` is woken where an arrival names the lease,
    /// and tells the gateway that holds it. The request is counted as put
    /// out by nobody there ([`Listed::named_by`]). The entry leaves the
    /// list at its lease's end, whatever its queue's word: the request's
    /// own host says whether a byte went.
    #[cfg(feature = "controller")]
    pub(crate) fn list_named(
        &self,
        part: Part,
        pools: u8,
        band: i32,
        waker: Waker,
    ) -> Option<Arc<Listed>> {
        self.list_as(part, pools, band, Mark::waking(waker), None)
    }

    /// The one body of a listing: `mark` is the entry's mark. `carried` is
    /// what a request that its host's own engine lists keeps for its
    /// put-back, and `None` says that the entry is a lease's
    /// ([`Self::list_named`]).
    fn list_as(
        &self,
        part: Part,
        pools: u8,
        band: i32,
        mark: Mark,
        carried: Option<Carried>,
    ) -> Option<Arc<Listed>> {
        if band >= self.over {
            return None;
        }
        let (class, reach) = self.entry_of(band)?;
        if reach == QueuePreemptible::Never {
            return None;
        }
        let turn = self.listings.fetch_add(1, Relaxed);
        let at = usize::try_from(turn % SHARDS as u64).unwrap_or(0);
        let shard = self.shards.get(at)?;
        let live = shard.live.get(class)?;
        let listed = Arc::new(Listed {
            mark,
            band,
            part,
            pools,
            class: u8::try_from(class).unwrap_or(0),
            shard: u8::try_from(at).unwrap_or(0),
            always: reach == QueuePreemptible::Always && carried.is_some(),
            turn,
            carried: carried.unwrap_or_default(),
            back: OnceLock::new(),
            charge: AtomicU8::new(UNASKED),
            estimated: AtomicU32::new(0),
            named: carried.is_none().then(|| AtomicI32::new(UNNAMED)),
        });
        let mut classes = shard.listed.lock();
        let of_class = classes.get_mut(class)?;
        let stand = usize::try_from(live.load(Relaxed)).unwrap_or(usize::MAX);
        if of_class.len() > stand.saturating_mul(2) {
            of_class.retain(|kept| kept.stands());
        }
        of_class.push(Arc::clone(&listed));
        live.fetch_add(1, Relaxed);
        Some(listed)
    }

    /// One request left the list: its class counts one less.
    fn left(&self, listed: &Listed) {
        let shard = self.shards.get(usize::from(listed.shard));
        let live = shard.and_then(|shard| shard.live.get(usize::from(listed.class)));
        if let Some(live) = live {
            live.fetch_sub(1, Relaxed);
        }
    }

    /// The first byte of the answer of `listed` goes: whether it may go.
    /// It may not where an arrival put the request out first. A request
    /// whose listing ended with its placement passes, and one that is told
    /// so again reads the same answer.
    ///
    /// A request of a queue that says `always` stays listed behind the
    /// byte: its mark alone says that a byte went, and its class counts it
    /// on. Any other request leaves the list here.
    pub(crate) fn first_byte(&self, listed: &Listed) -> bool {
        if listed.always {
            return listed.take(SENT) || !listed.sent_none();
        }
        self.commit(listed)
    }

    /// Commit without exposing a `SENT` mark that an arrival could take.
    pub(crate) fn commit(&self, listed: &Listed) -> bool {
        if listed.take(COMMITTED) || (listed.always && listed.mark.turn(SENT, COMMITTED)) {
            self.left(listed);
            return true;
        }
        !listed.mark.was_put_out()
    }

    /// The placement of `listed` ended: whether the request was put out
    /// and its room is to hand on now. One that may still be put out leaves
    /// the list here. One that an arrival put out is marked as handed on,
    /// by one compare-and-swap: a second word of its end reads `false`, so
    /// one request put out hands one room on.
    pub(crate) fn ended(&self, listed: &Listed) -> bool {
        if listed.mark.end() {
            self.left(listed);
            return false;
        }
        listed.mark.hands()
    }

    /// The host's wait for `listed` is let go: whether the request stands
    /// put out with its placement still to end. The engine then keeps its
    /// listing for that end, which hands its room on ([`Self::ended`]). A
    /// request that may still be put out leaves the list here.
    pub(crate) fn let_go(&self, listed: &Listed) -> bool {
        if listed.mark.end() {
            self.left(listed);
            return false;
        }
        listed.mark.unhanded()
    }

    /// Whether a request of a band under `floor` stands listed, read off
    /// the counts with no lock: the classes of the entries under the one
    /// whose lowest band is `floor`.
    fn any_under(&self, floor: i32) -> bool {
        let classes = self.under(floor);
        let counts = |shard: &Shard| {
            shard
                .live
                .iter()
                .take(classes)
                .any(|live| live.load(Relaxed) != 0)
        };
        self.shards.iter().any(counts)
    }

    /// Puts out one listed request of a band under `floor`, the lowest band
    /// of the arrival's entry, whose part `serves` the arrival: the one put
    /// out, or `None`.
    ///
    /// The counts are read first: where every class under the entry reads
    /// zero, nothing more is read and no lock is taken. Else the classes
    /// are walked the lowest first, each shard from its newest entry, and
    /// [`REACH`] entries are read at the most over all of them, ended ones
    /// too. A request that has sent no byte goes ahead of one that has
    /// sent one, which stands listed under `always` alone: the walk stops
    /// behind the first class that holds a request which serves and has
    /// sent nothing, and goes on past a class whose requests that serve
    /// all sent a byte. Of the requests read, one that sent nothing goes
    /// first, then the one of the lowest queue, and of that queue the one
    /// placed last, whatever the number of its band: one compare-and-swap
    /// takes its mark, from the word the walk read. Where its first byte
    /// or its end took the mark first, nobody is put out.
    ///
    /// `by` is the arrival's band. A lease that a controller listed takes
    /// it ahead of its mark, by one compare-and-swap from [`UNNAMED`]: the
    /// arrival whose band the entry takes tries the mark, and any other
    /// gives up there, as where the mark is lost. The walk holds no lock
    /// where it ends, so two arrivals may choose one request. The lease's
    /// end reads the mark first, so it reads the band of the one arrival
    /// that put the request out, and never ahead of that write.
    pub(crate) fn put_out(
        &self,
        floor: i32,
        by: i32,
        serves: impl Fn(Part, u8) -> bool,
    ) -> Option<Arc<Listed>> {
        if !self.any_under(floor) {
            return None;
        }
        let mut reach = REACH;
        // The choice so far, with the word its mark read: [`TAKEN`] for a
        // request that sent nothing, which sorts ahead of [`SENT`].
        let mut best: Option<(Arc<Listed>, u8)> = None;
        for class in 0..self.under(floor) {
            let stands = |shard: &&Shard| {
                let live = shard.live.get(class);
                live.is_some_and(|live| live.load(Relaxed) != 0)
            };
            let holding = self.shards.iter().filter(stands).count();
            if holding == 0 {
                continue;
            }
            // Each shard that holds a request of the class gives its
            // newest entries, two at the least.
            let share = (reach / holding).max(2);
            for shard in self.shards.iter().filter(stands) {
                let classes = shard.listed.lock();
                let Some(of_class) = classes.get(class) else {
                    continue;
                };
                for listed in of_class.iter().rev().take(share.min(reach)) {
                    reach -= 1;
                    let word = listed.mark.word.load(Relaxed);
                    if word > SENT || !serves(listed.part, listed.pools) {
                        continue;
                    }
                    // The class is the request's queue. Its band's number
                    // plays no part: it only picked the queue.
                    let key =
                        |listed: &Listed, word: u8| (word, listed.class, Reverse(listed.turn));
                    let better =
                        |(best, read): &(Arc<Listed>, u8)| key(listed, word) < key(best, *read);
                    if best.as_ref().is_none_or(better) {
                        best = Some((Arc::clone(listed), word));
                    }
                }
                if reach == 0 {
                    break;
                }
            }
            if best.as_ref().is_some_and(|(_, word)| *word == TAKEN) || reach == 0 {
                break;
            }
        }
        let (out, word) = best?;
        let names = out.named.as_ref().is_none_or(|named| {
            let took = named.compare_exchange(UNNAMED, by, Relaxed, Relaxed);
            took.is_ok()
        });
        // Ahead of its first byte the request is put out to be put back,
        // and behind it to end.
        let to = if word == TAKEN { PUT_OUT } else { CUT };
        if !names || !out.mark.turn(word, to) {
            return None;
        }
        self.left(&out);
        out.wake();
        Some(out)
    }

    /// The room of a request put out is owed to its order: its placement
    /// ended, and no ticket took the room in that call. The upkeep's pass
    /// hands the room on ([`Self::take_owed`]).
    pub(crate) fn owe(&self) {
        self.owed.fetch_add(1, Relaxed);
    }

    /// Takes one room that is owed: whether one was.
    pub(crate) fn take_owed(&self) -> bool {
        let less = |owed: u32| owed.checked_sub(1);
        self.owed.try_update(Relaxed, Relaxed, less).is_ok()
    }

    /// Nothing is owed more: no ticket waits for a room.
    fn forgive(&self) {
        if self.owed.load(Relaxed) != 0 {
            self.owed.store(0, Relaxed);
        }
    }

    /// Drops every ended entry: the upkeep's pass, once a second. Where no
    /// listing comes, an entry whose mark has ended stands until this pass
    /// and no longer.
    pub(super) fn sweep(&self) {
        for shard in &self.shards {
            let mut classes = shard.listed.lock();
            for of_class in classes.iter_mut().filter(|of_class| !of_class.is_empty()) {
                of_class.retain(|kept| kept.stands());
                if of_class.is_empty() {
                    *of_class = Vec::new();
                }
            }
        }
    }

    /// How many entries the list holds, live and ended, and how many of
    /// them are live.
    #[cfg(test)]
    pub(crate) fn held(&self) -> (usize, usize) {
        let mut held = (0, 0);
        for shard in &self.shards {
            let classes = shard.listed.lock();
            for of_class in classes.iter() {
                held.0 += of_class.len();
                held.1 += of_class.iter().filter(|kept| kept.stands()).count();
            }
        }
        held
    }
}

impl LoadLimits {
    /// The list of the requests an arrival may put out: `None` under
    /// entries that state no right.
    pub(crate) fn put_out_list(&self) -> Option<&List> {
        self.outs.as_deref()
    }

    /// These load limits as their list keeps them, for a caller that holds
    /// them by reference alone: `None` where they keep no list, or go.
    pub(crate) fn listing(&self) -> Option<Arc<Self>> {
        self.outs.as_deref()?.room.upgrade()
    }

    /// What an arrival of `part` on the pools `pools` lacks on each load
    /// limit, under the ceiling of a band of `level`: the load limit's use
    /// and the part, less that ceiling, read as the booking's own rule
    /// reads them ([`Self::book`]). A host that keeps to a share lacks by
    /// the booking's two tests, and by the larger: what its other parts
    /// stand over the share's bound ([`Self::own_bound`]), and what
    /// the room lacks for the part beside them. A request that large lets
    /// both tests pass behind its end. At the whole share the second is
    /// the larger. A part over a load limit's whole ceiling lacks what
    /// stands over the reopen mark. A load limit that sizes no request
    /// lacks nothing, whatever its use: it only gates.
    fn lacks(&self, part: impl Booked, pools: u8) -> [f64; RULES] {
        let mut lacks = [f64::NEG_INFINITY; RULES];
        let shared = self.hold.share < 1.0;
        let limits = self.rules.iter().zip(&self.sums);
        for (lack, (rule, sums)) in lacks.iter_mut().zip(limits) {
            if !sizes(rule) {
                continue;
            }
            let asked = asks(rule, part, pools);
            let added = self.added(rule) + self.added_left(rule);
            let (held, whole, sent) = if shared {
                sums.whole_and_sent()
            } else {
                let (held, whole) = sums.whole();
                (held, whole, 0.0)
            };
            let ceiling = self.hold.entries.ceiling_of(part.level(), whole);
            *lack = if asked > whole {
                held + added - rule.reopen * ceiling
            } else {
                let room = ceiling - held;
                let over_share = added - self.own_bound(room, sent);
                over_share.max(added + asked - room)
            };
        }
        lacks
    }

    /// What an arrival of `band` has to do behind the filing of its ticket,
    /// read with no lock: whether its own request may be listed where it
    /// takes its turn up, and whether a request stands listed that it may
    /// put out.
    ///
    /// Its request may be listed where its band lies under an entry that
    /// states the right, and its own entry lets its requests be put out
    /// ([`List::holds`]). It may put a request out where its own entry
    /// states the right and a class under that entry counts a request: the
    /// look reads those counts again ([`Self::put_out`]). An arrival that
    /// reads no to both takes no lock for either.
    pub(crate) fn sought(&self, band: i32) -> (bool, bool) {
        let Some(list) = self.outs.as_deref() else {
            return (false, false);
        };
        let floor = self.hold.entries.right_of(band);
        let looks = floor.is_some_and(|floor| list.any_under(floor));
        (list.holds(band), looks)
    }

    /// Puts one placed request out for an arrival of `band` that does not
    /// fit, whose part `part` books the pools `pools`: the band of the
    /// request put out, or `None`.
    ///
    /// Nobody is put out for a band whose entry states no right. The
    /// request put out is of a band under the arrival's entry, and its part
    /// is at least what the arrival lacks on each load limit that sizes a
    /// request ([`Self::lacks`]): where the arrival lacks nothing by size,
    /// any listed request serves. The lacks are read once, behind the
    /// list's counts: an arrival that finds every count at zero reads no
    /// load limit.
    ///
    /// Nobody is put out for a lack on a load limit whose count of sends
    /// takes no end ([`ends_free`]). No send's end frees room there, so a
    /// request put out behind its send would go for nothing. A request
    /// that its host's own engine listed and has not sent is passed over
    /// too, though its booking would end with it: such an entry does not
    /// say whether its request was sent.
    ///
    /// The request is counted as put out here, by both bands. A lease that
    /// a controller listed is only named here: the arrival's band is left
    /// with its entry, and its controller counts it where the lease ends
    /// with no byte sent ([`Self::count_put_out`]).
    pub(crate) fn put_out(&self, part: Part, pools: u8, band: i32) -> Option<i32> {
        let list = self.outs.as_deref()?;
        let floor = self.hold.entries.right_of(band)?;
        if !list.any_under(floor) {
            return None;
        }
        let level = self.hold.entries.level_of(band);
        let lacks = if self.sized() {
            let part = Left(part);
            self.lacks(Under { part, level }, pools)
        } else {
            self.lacks(Under { part, level }, pools)
        };
        let mut limits = self.rules.iter().zip(lacks);
        if limits.any(|(rule, lack)| lack > 0.0 && !ends_free(rule)) {
            return None;
        }
        let sized = self.sized();
        let serves = |listed: Part, on: u8| {
            let limits = self.rules.iter().zip(lacks);
            limits.into_iter().all(|(rule, lack)| {
                let frees = if sized {
                    asks(rule, Left(listed), on)
                } else {
                    asks(rule, listed, on)
                };
                lack <= 0.0 || frees >= lack
            })
        };
        let out = list.put_out(floor, band, serves)?;
        if out.named.is_none() {
            self.counts.put_out(out.band, band);
        }
        Some(out.band)
    }

    /// Counts one request of `band` as put out by an arrival of `by`: a
    /// controller's count, at the end of a lease that it named and that
    /// ended with no byte sent ([`Listed::named_by`]).
    #[cfg(feature = "controller")]
    pub(crate) fn count_put_out(&self, band: i32, by: i32) {
        self.counts.put_out(band, by);
    }

    /// Drops the ended entries of the list these load limits keep: the
    /// upkeep's pass. A room that is owed is owed to a ticket that waits:
    /// where none does, nothing is owed more.
    pub(super) fn sweep_put_out(&self) {
        if let Some(list) = self.outs.as_deref() {
            list.sweep();
            if self.latch.load(Relaxed) & WAITS == 0 {
                list.forgive();
            }
        }
    }
}

/// Whether a load limit sizes a request: its sum names a `sent.` term, or
/// the tokens left to prefill.
fn sizes(rule: &LoadLimitRule) -> bool {
    rule.terms.sent_requests != 0.0 || rule.terms.sent_tokens != 0.0 || rule.uncached != 0.0
}

/// Whether the end of a sent request frees its part on `rule`: each count
/// of sends that the load limit reads takes ends. A count with a time
/// limit (`sent_ttl_ms`) reads a send to that limit, whatever ends.
fn ends_free(rule: &LoadLimitRule) -> bool {
    let counts = [&rule.sent, &rule.untold, &rule.left];
    counts.into_iter().flatten().all(|count| count.takes_ends())
}

/// What `part`, on the pools `pools`, adds to the use of `rule`: its
/// request and its tokens by the load limit's terms, and the tokens it
/// leaves to prefill where its load limits read them.
fn asks(rule: &LoadLimitRule, part: impl Booked, pools: u8) -> f64 {
    if pools & (1 << rule.pool) == 0 {
        return 0.0;
    }
    let whole = part.whole();
    let left = if part.sized() {
        f64::from(whole.uncached) * rule.uncached
    } else {
        0.0
    };
    rule.asked(whole) + left
}

#[cfg(test)]
#[path = "../../../../tests/unit/engine/framework/admission/put_out/tests.rs"]
mod tests;
