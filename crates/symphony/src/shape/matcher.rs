//! The matcher: a [`Pattern`] run over text as it arrives, decided as soon as the text decides it;
//! and the same machine run as a search, for where a pattern that must end at a given place starts.

use std::{collections::VecDeque, ops::Range};

use super::{Atom, Class, End, Pattern, Slot};

/// The most a matcher holds undecided by default, in bytes: 8 KiB. A pattern whose decision needs
/// more text than this, a header longer than any a template writes, is no match.
pub const HOLD_CAP: usize = 8 * 1024;

/// What the text fed so far says about the pattern.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// More text can still change the answer.
    Pending,
    /// The pattern matches, and no continuation of the text can change the match.
    Matched(Match),
    /// The pattern does not match, whatever follows.
    NoMatch,
}

/// A match, in byte offsets of the text the matcher was fed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Match {
    end: usize,
    ending: Option<usize>,
    spans: [Option<(usize, usize)>; SLOTS],
}

impl Match {
    /// Where the match ends. The bytes from here on follow it: they are not part of it, a
    /// lookahead's included.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Which of the matcher's ends closed the match, by its place in the list; `None` for a
    /// matcher given no ends.
    pub fn ending(&self) -> Option<usize> {
        self.ending
    }

    /// The bytes the run captured as `slot`, if a run did.
    pub fn span(&self, slot: Slot) -> Option<Range<usize>> {
        self.spans[slot_index(slot)].map(|(start, end)| start..end)
    }

    /// The same match in a text that starts `by` bytes later, where every byte of it stands.
    fn moved(&mut self, by: usize) {
        self.end = self.end.saturating_sub(by);
        for (start, end) in self.spans.iter_mut().flatten() {
            *start = start.saturating_sub(by);
            *end = end.saturating_sub(by);
        }
    }

    /// The same match, had its thread come from one that held what `new` holds at the place
    /// `until`: see [`renote`].
    fn noted_as(&mut self, new: &Thread, until: usize) {
        renote(&mut self.end, &mut self.spans, new, until);
    }
}

/// A pattern run over text as it arrives.
///
/// The answer is the one Python's `regex` module gives when it matches the pattern, followed by
/// one of its ends, at the start of the whole text: `match` under `DOTALL`, the dialect response
/// templates are written in. That is the first match in backtracking order: a greedy run would
/// rather take one more character and a lazy one would rather stop, an optional literal is taken
/// before it is skipped, and of the ends the first in the list is tried first. The matcher keeps
/// every alternative alive at once, in that order, one thread per place in the pattern (a small
/// Pike VM), so it reads each character once and holds no text but what it is fed.
///
/// It answers as soon as no continuation of the text can change the answer:
///
/// - a match, when a thread has reached the end of the pattern and no thread before it in that
///   order is still alive: `\w+` that has read `get` waits for the character after it, while a
///   pattern that ends in a literal is decided by the literal's last character;
/// - no match, when every thread has died;
/// - `\b` at the edge of the text fed so far waits for the next character, or for the end of the
///   text; it is never read as false for want of one;
/// - past [`HOLD_CAP`] bytes still undecided, or the cap [`hold_cap`](Self::hold_cap) sets, no
///   match.
///
/// Fed past its answer, it keeps the text and gives the same answer.
#[derive(Clone, Debug)]
pub struct Matcher<'p> {
    machine: Machine<'p>,
    cap: Option<usize>,
    /// Every byte fed.
    held: String,
    /// How far into `held` the threads have read.
    at: usize,
    /// The character before `at`, which `\b` reads; at the start, the one before the text.
    before: Option<char>,
    /// The threads alive at `at`, in priority order, each at the instruction it reads next.
    threads: Vec<Thread>,
    /// The best match found so far. Every thread in `threads` comes before it in priority, and
    /// it stands once they have all died.
    found: Option<Match>,
    /// The answer, once there is one: the match, or none.
    answer: Option<Option<Match>>,
    /// Room the threads reuse, so that reading a character allocates nothing.
    spare: Vec<Thread>,
    /// The place behind the opener fed last ([`feed_opener`](Self::feed_opener)), until this
    /// matcher reads the character after it and a new matcher starts there beside it.
    opener: Option<usize>,
    /// The places [`restart`](Self::restart) can move to, in order, each as its distance from the
    /// one before it, the first from the start of the text.
    restarts: VecDeque<usize>,
    /// The last place of `restarts`, in `held`.
    restarted: usize,
    /// How many places have left `restarts`.
    left: usize,
    /// What the new matcher had noted, for each place of `restarts` where this one came to its
    /// instructions with other places noted, in the same order.
    renoted: VecDeque<Renoted>,
    /// The threads of a new matcher started behind an opener fed again and read beside this one:
    /// empty once the two stand alike, a match has parted them or the new one has died. An
    /// opener fed once more while it alone is read makes it the `older` of two.
    fresh: Vec<Thread>,
    /// The place the matcher of `fresh` started at, in `held`.
    fresh_from: usize,
    /// The new matcher before that of `fresh`, where the opener was fed once more while it was
    /// still read: the two are read beside this one, so a text that writes its opener twice
    /// keeps both places. Empty as `fresh` is.
    older: Vec<Thread>,
    /// The place the matcher of `older` started at, in `held`.
    older_from: usize,
    /// Whether an opener fed again has left no place: its new matcher died, a match parted the
    /// two, it stood as this one while an older one was still read, or it found two read beside
    /// already. The bytes before a later place would hold that opener, and a caller keeps a
    /// matcher started again only where the bytes it gives back hold no opener but the last: no
    /// matcher starts behind a later one.
    lost: bool,
}

/// What a new matcher had noted where the matcher that reads on came to stand at its
/// instructions, as many and in the same order, with other places noted: started again at that
/// place, the one that reads on takes these for its own.
#[derive(Clone, Copy, Debug)]
struct Renoted {
    /// Which place it belongs to, counted from the first a matcher noted.
    nth: usize,
    /// How far behind the place the two were compared.
    until: usize,
    /// What every leaf of the new matcher held there, in a text that starts at the place.
    noted: Thread,
}

/// What became of a new matcher read beside the one that holds the text, at one character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Beside {
    /// It reads on.
    Read,
    /// The two stand alike and its place is noted.
    Noted,
    /// It left no place: it died, a match parted the two, or its place came out of order.
    Lost,
}

/// How many slots a match captures.
const SLOTS: usize = 3;

fn slot_index(slot: Slot) -> usize {
    match slot {
        Slot::Name => 0,
        Slot::Key => 1,
        Slot::Value => 2,
    }
}

/// One instruction of a matcher's program.
#[derive(Clone, Copy, Debug)]
enum Op<'p> {
    /// Read this character.
    Char(char),
    /// Read a character of the class.
    Class(&'p Class),
    /// Go on at both, the first before the second.
    Split(usize, usize),
    /// Go on there.
    Jump(usize),
    /// `\b`.
    Boundary,
    /// A captured run starts.
    Open(usize),
    /// A captured run ends.
    Close(usize),
    /// The match ends here; what follows is looked ahead at.
    Mark,
    /// A match, through the end at this place in the matcher's list, if it has ends.
    Done(Option<usize>),
}

/// One alternative: where it is in the program, where it started, and what it has captured.
#[derive(Clone, Copy, Debug)]
struct Thread {
    pc: usize,
    /// Where its match starts: the start of the text for a matcher, the place it was started at
    /// for a search.
    start: usize,
    /// Where its match ends, once it has passed the mark.
    end: usize,
    /// Where each slot's run started.
    open: [usize; SLOTS],
    spans: [Option<(usize, usize)>; SLOTS],
}

impl Thread {
    /// A thread at the program's start, its match starting at `start`.
    fn at_start(start: usize) -> Self {
        Self {
            pc: 0,
            start,
            end: start,
            open: [start; SLOTS],
            spans: [None; SLOTS],
        }
    }

    /// Whether this thread, [`moved`](Self::moved) to a text that starts at `from`, is `new`, a
    /// thread of a matcher started there: it reads the same instruction next, and every place it
    /// has noted, one before `from` taken as `from`, is the place `new` has noted. Where a thread
    /// started is left out: for a matcher that is the start of its text, and no matcher reads it.
    fn stands_as(&self, new: &Self, from: usize) -> bool {
        let moved = |place: usize| place.max(from);
        self.pc == new.pc
            && moved(self.end) == new.end
            && self
                .open
                .iter()
                .zip(&new.open)
                .all(|(open, new)| moved(*open) == *new)
            && self
                .spans
                .iter()
                .zip(&new.spans)
                .all(|(span, new)| span.map(|(start, end)| (moved(start), moved(end))) == *new)
    }

    /// The same thread over a text that starts `by` bytes later: a place it noted before that
    /// start falls to the start, which is where [`stands_as`](Self::stands_as) held it.
    fn moved(&mut self, by: usize) {
        self.end = self.end.saturating_sub(by);
        for open in &mut self.open {
            *open = open.saturating_sub(by);
        }
        for (start, end) in self.spans.iter_mut().flatten() {
            *start = start.saturating_sub(by);
            *end = end.saturating_sub(by);
        }
    }

    /// Whether this thread has noted the places `other` has.
    fn noted_alike(&self, other: &Self) -> bool {
        self.end == other.end && self.open == other.open && self.spans == other.spans
    }

    /// The same thread, had it come from a thread that held what `new` holds at the place
    /// `until`: see [`renote`]. A run still open that started there or before started where
    /// `new` has it.
    fn noted_as(&mut self, new: &Self, until: usize) {
        renote(&mut self.end, &mut self.spans, new, until);
        for (open, new) in self.open.iter_mut().zip(new.open) {
            if *open <= until {
                *open = new;
            }
        }
    }
}

/// Gives a match's end and its captured runs what a thread that came from `new`, as that stood
/// at the place `until`, would hold: what was noted behind that place stays, since every thread
/// that reads the same instructions from there on notes it alike, and what was noted there or
/// before is what `new` had noted. A run that closed behind the place and started there or
/// before started where `new` had it open.
fn renote(
    end: &mut usize,
    spans: &mut [Option<(usize, usize)>; SLOTS],
    new: &Thread,
    until: usize,
) {
    if *end <= until {
        *end = new.end;
    }
    for ((span, new_span), new_open) in spans.iter_mut().zip(new.spans).zip(new.open) {
        *span = match *span {
            Some((start, end)) if end > until => {
                Some((if start > until { start } else { new_open }, end))
            }
            _ => new_span,
        };
    }
}

/// What [`Machine::follow`] knows of the next character.
#[derive(Clone, Copy)]
enum Next {
    /// This character, or the end of the text.
    Known(Option<char>),
    /// Not fed yet.
    Unknown,
}

/// A program, the word class its `\b` reads, and the room following its threads reuses, shared by
/// [`Matcher`] and [`Suffix`].
#[derive(Clone, Debug)]
struct Machine<'p> {
    program: Vec<Op<'p>>,
    word: &'p Class,
    /// Where the threads go next, in priority order: filled by [`follow`](Self::follow).
    leaves: Vec<Thread>,
    stack: Vec<Thread>,
    /// The instructions [`follow`](Self::follow) has reached, by its generation.
    visited: Vec<u32>,
    generation: u32,
}

impl<'p> Machine<'p> {
    fn new(program: Vec<Op<'p>>, word: &'p Class) -> Self {
        let visited = vec![0; program.len()];
        Self {
            program,
            word,
            leaves: Vec::new(),
            stack: Vec::new(),
            visited,
            generation: 0,
        }
    }

    /// Follow every thread of `threads` through the instructions that read no character, and leave
    /// in `leaves`, in priority order, where they arrive: at a character to read, at a match, and,
    /// while the next character is unknown, at `\b`, which waits for it. `before` is the character
    /// before `at`, the place the threads stand. An instruction is reached once, by the first
    /// thread to get there: any later one would do the same from there, with less priority.
    fn follow(&mut self, threads: &[Thread], next: Next, before: Option<char>, at: usize) {
        self.generation = match self.generation.checked_add(1) {
            Some(generation) => generation,
            None => {
                self.visited.fill(0);
                1
            }
        };
        self.leaves.clear();
        for &start in threads {
            self.stack.push(start);
            while let Some(mut thread) = self.stack.pop() {
                let pc = thread.pc;
                if self.visited[pc] == self.generation {
                    continue;
                }
                self.visited[pc] = self.generation;
                match self.program[pc] {
                    Op::Char(_) | Op::Class(_) | Op::Done(_) => self.leaves.push(thread),
                    Op::Split(first, second) => {
                        self.stack.push(Thread {
                            pc: second,
                            ..thread
                        });
                        self.stack.push(Thread {
                            pc: first,
                            ..thread
                        });
                    }
                    Op::Jump(to) => self.stack.push(Thread { pc: to, ..thread }),
                    Op::Boundary => match next {
                        Next::Unknown => self.leaves.push(thread),
                        Next::Known(after) => {
                            let word = |c: Option<char>| c.is_some_and(|c| self.word.contains(c));
                            if word(before) != word(after) {
                                thread.pc += 1;
                                self.stack.push(thread);
                            }
                        }
                    },
                    Op::Open(slot) => {
                        thread.open[slot] = at;
                        thread.pc += 1;
                        self.stack.push(thread);
                    }
                    Op::Close(slot) => {
                        thread.spans[slot] = Some((thread.open[slot], at));
                        thread.pc += 1;
                        self.stack.push(thread);
                    }
                    Op::Mark => {
                        thread.end = at;
                        thread.pc += 1;
                        self.stack.push(thread);
                    }
                }
            }
        }
    }

    /// Whether `thread`, at a leaf, reads `next`.
    fn reads(&self, thread: &Thread, next: char) -> bool {
        match self.program[thread.pc] {
            Op::Char(expected) => expected == next,
            Op::Class(class) => class.contains(next),
            _ => false,
        }
    }
}

impl<'p> Matcher<'p> {
    /// A matcher for `pattern` followed by one of `ends` (none: the pattern alone), at the start
    /// of the text it is fed. `word` is the class `\b` reads, and `before` the character just
    /// before the text (`None` at the start of the output), which `\b` at the text's start reads.
    /// It holds at most [`HOLD_CAP`] bytes undecided.
    pub fn new(
        pattern: &'p Pattern,
        ends: &'p [End],
        word: &'p Class,
        before: Option<char>,
    ) -> Self {
        Self {
            machine: Machine::new(compile(pattern, ends), word),
            cap: Some(HOLD_CAP),
            held: String::new(),
            at: 0,
            before,
            threads: vec![Thread::at_start(0)],
            found: None,
            answer: None,
            spare: Vec::new(),
            opener: None,
            restarts: VecDeque::new(),
            restarted: 0,
            left: 0,
            renoted: VecDeque::new(),
            fresh: Vec::new(),
            fresh_from: 0,
            older: Vec::new(),
            older_from: 0,
            lost: false,
        }
    }

    /// The same matcher holding at most `cap` bytes undecided, or any number with `None`.
    #[must_use]
    pub fn hold_cap(mut self, cap: Option<usize>) -> Self {
        self.cap = cap;
        self
    }

    /// Append the next bytes of the text and say what the text fed so far decides.
    pub fn feed(&mut self, text: &str) -> Verdict {
        self.held.push_str(text);
        if self.answer.is_none() {
            self.answer = self.read();
        }
        self.verdict()
    }

    /// Append `opener`, the text this matcher started right after, written again, and say what
    /// the text fed so far decides. A new matcher of the same pattern would start behind it; where
    /// this one comes to stand as that one does, there or further on,
    /// [`restart`](Self::restart) can move it there.
    pub(crate) fn feed_opener(&mut self, opener: &str) -> Verdict {
        let verdict = self.feed(opener);
        // Noted also where the cap ended the reading inside the opener: started again, this
        // matcher reads on to the place.
        self.opener = Some(self.held.len());
        verdict
    }

    /// No more text will come: the answer for the text fed.
    pub fn finish(&mut self) -> Verdict {
        if self.answer.is_none() {
            self.answer = Some(self.at_end());
        }
        self.verdict()
    }

    /// Once there is no match: become the matcher that started behind the first opener fed
    /// ([`feed_opener`](Self::feed_opener)) behind which this one came to stand as that new
    /// matcher does, and that has been fed every byte after it. The bytes before that place
    /// leave and are returned; the cap is counted from it, and the answer is the one the
    /// remaining text decides. `None`, and nothing moves, where there is a match, no answer yet,
    /// or no such place.
    ///
    /// From such a place on the two matchers read alike: the same instructions in the same order,
    /// and no match found before it. What each had noted by then is the same as well, or this
    /// one takes here what the new one had noted ([`Renoted`]). So a caller that would give
    /// every byte back and read them again from each opener in turn steps each byte once. Two
    /// new matchers at most are read beside this one at a time, so a text that writes its
    /// opener twice keeps both places: where the text behind the first decides no match either,
    /// the next call moves to the second.
    pub(crate) fn restart(&mut self) -> Option<String> {
        if !matches!(self.answer, Some(None)) {
            return None;
        }
        let place = self.restarts.pop_front()?;
        let nth = self.left;
        self.left += 1;
        let renoted = match self.renoted.front() {
            Some(renoted) if renoted.nth == nth => self.renoted.pop_front(),
            _ => None,
        };
        let before = self.held.drain(..place).collect();
        self.at -= place;
        self.restarted -= place;
        self.opener = self.opener.map(|opener| opener - place);
        // A matcher still read beside this one started behind a later opener.
        self.fresh_from = self.fresh_from.saturating_sub(place);
        self.older_from = self.older_from.saturating_sub(place);
        let beside = self.older.iter_mut().chain(&mut self.fresh);
        for thread in self.threads.iter_mut().chain(beside) {
            thread.moved(place);
        }
        if let Some(found) = &mut self.found {
            found.moved(place);
        }
        if let Some(Renoted { until, noted, .. }) = renoted {
            for thread in &mut self.threads {
                thread.noted_as(&noted, until);
            }
            if let Some(found) = &mut self.found {
                found.noted_as(&noted, until);
            }
        }
        self.answer = if self.cap.is_some_and(|cap| self.at > cap) {
            Some(None)
        } else {
            self.read()
        };
        Some(before)
    }

    /// Every byte fed so far, decided or not: what a caller gives back when there is no match, and
    /// what follows a match from its [`end`](Match::end) on.
    pub fn held(&self) -> &str {
        &self.held
    }

    /// The bytes fed, taken back.
    pub fn into_held(self) -> String {
        self.held
    }

    fn verdict(&self) -> Verdict {
        match &self.answer {
            None => Verdict::Pending,
            Some(Some(found)) => Verdict::Matched(found.clone()),
            Some(None) => Verdict::NoMatch,
        }
    }

    /// Read the held text from where the threads stand, and the answer, if it is decided.
    fn read(&mut self) -> Option<Option<Match>> {
        while let Some(next) = self.held[self.at..].chars().next() {
            if let Some(answer) = self.step(next) {
                return Some(answer);
            }
            if self.cap.is_some_and(|cap| self.at > cap) {
                return Some(None);
            }
        }
        self.at_edge()
    }

    /// Read `next`: the answer, if the threads that read it leave one, or `None` once they have
    /// moved past it.
    fn step(&mut self, next: char) -> Option<Option<Match>> {
        if self.opener == Some(self.at) {
            // Behind an opener fed again: a new matcher starts here, read beside this one.
            self.opener = None;
            self.start_beside();
        }
        let (older, fresh) = (!self.older.is_empty(), !self.fresh.is_empty());
        if older {
            self.machine
                .follow(&self.older, Next::Known(Some(next)), self.before, self.at);
            std::mem::swap(&mut self.machine.leaves, &mut self.older);
        }
        if fresh {
            self.machine
                .follow(&self.fresh, Next::Known(Some(next)), self.before, self.at);
            std::mem::swap(&mut self.machine.leaves, &mut self.fresh);
        }
        self.machine
            .follow(&self.threads, Next::Known(Some(next)), self.before, self.at);
        if older || fresh {
            self.read_beside(next, older, fresh);
        }
        let mut alive = std::mem::take(&mut self.spare);
        alive.clear();
        for thread in &self.machine.leaves {
            if let Op::Done(ending) = self.machine.program[thread.pc] {
                // Every thread after this one comes after its match in priority: they are cut.
                self.found = Some(matched(thread, ending));
                break;
            }
            if self.machine.reads(thread, next) {
                alive.push(Thread {
                    pc: thread.pc + 1,
                    ..*thread
                });
            }
        }
        if alive.is_empty() {
            self.spare = alive;
            // This matcher does not read `next`: those beside it have, and are dropped.
            self.fresh.clear();
            self.older.clear();
            return Some(self.found.take());
        }
        self.spare = std::mem::replace(&mut self.threads, alive);
        self.at += next.len_utf8();
        self.before = Some(next);
        None
    }

    /// Starts a new matcher at the place this matcher has read to, behind the opener fed again.
    /// One still read beside is kept as the older of two; an opener that finds two read, or
    /// comes behind one that left no place, leaves none.
    fn start_beside(&mut self) {
        if self.lost {
            return;
        }
        if !self.fresh.is_empty() {
            if !self.older.is_empty() {
                self.lost = true;
                return;
            }
            std::mem::swap(&mut self.fresh, &mut self.older);
            self.older_from = self.fresh_from;
        }
        self.fresh.clear();
        self.fresh.push(Thread::at_start(self.at));
        self.fresh_from = self.at;
    }

    /// Reads the new matchers beside this one at `next` ([`read_one`](Self::read_one)), the
    /// older first, so that their places are noted in the order of the text. One that leaves no
    /// place ends the noting behind it: the younger is dropped with an older one that leaves
    /// none, and a younger one that stands as this matcher does while the older is still read
    /// leaves none either. `older_read` and `fresh_read` say which of the two came to this
    /// character: one that has no leaf left there has died, and leaves none as well.
    fn read_beside(&mut self, next: char, older_read: bool, fresh_read: bool) {
        let mut older = std::mem::take(&mut self.older);
        let mut fresh = std::mem::take(&mut self.fresh);
        let mut in_order = true;
        if older_read {
            match self.read_one(&mut older, self.older_from, next, true) {
                Beside::Noted => {}
                Beside::Read => in_order = false,
                Beside::Lost => {
                    self.lost = true;
                    fresh.clear();
                }
            }
        }
        if fresh_read && self.read_one(&mut fresh, self.fresh_from, next, in_order) == Beside::Lost
        {
            self.lost = true;
        }
        self.older = older;
        self.fresh = fresh;
    }

    /// With a new matcher read beside this one, `new` holding its leaves at this place: where
    /// this matcher's leaves just followed stand at the same instructions, as many and in the
    /// same order, and no match is found yet, the two read alike from here on: a thread is read
    /// by its instruction alone. The place the new one started at, `from`, is then one
    /// [`restart`](Self::restart) can move to, where each leaf holds what its counterpart does
    /// ([`Thread::stands_as`]), or where the leaves of the new matcher all hold the same places:
    /// whichever of them a later thread comes from, those are what it would hold, and they are
    /// kept with the place ([`Renoted`]). Otherwise the new one reads `next` as well, until a
    /// match of either parts the two for good or it dies. A header that begins with a captured
    /// run stands as a new one a character behind its opener, one that has closed its name
    /// behind the new one's name, and one that holds a run open once that run has ended. The
    /// place is noted only `in_order`, with no older new matcher still read. Where this matcher
    /// would come to `from` holding the set of the place before
    /// ([`takes_a_set_behind`](Self::takes_a_set_behind)), what its leaves hold now is no
    /// measure: the new one stands by a set of its own alone.
    fn read_one(
        &mut self,
        new: &mut Vec<Thread>,
        from: usize,
        next: char,
        in_order: bool,
    ) -> Beside {
        if new.is_empty() {
            // No leaf: the new matcher died where it came to its instructions.
            return Beside::Lost;
        }
        let machine = &self.machine;
        let leaves = || machine.leaves.iter().zip(new.iter());
        let same = self.found.is_none()
            && machine.leaves.len() == new.len()
            && leaves().all(|(thread, other)| thread.pc == other.pc);
        let alike = same
            && leaves().all(|(thread, other)| thread.stands_as(other, from))
            && !self.takes_a_set_behind(from);
        let renoted = match new.split_first() {
            Some((first, rest)) if same && !alike => {
                rest.iter().all(|other| other.noted_alike(first)).then(|| {
                    let mut noted = *first;
                    noted.moved(from);
                    Renoted {
                        nth: self.left + self.restarts.len(),
                        until: self.at - from,
                        noted,
                    }
                })
            }
            _ => None,
        };
        let stands = alike || renoted.is_some();
        let noted = stands && in_order;
        if noted {
            self.restarts.push_back(from - self.restarted);
            self.restarted = from;
            self.renoted.extend(renoted);
        }
        let parted = self.found.is_some()
            || new
                .iter()
                .any(|thread| matches!(machine.program[thread.pc], Op::Done(_)));
        if stands || parted {
            new.clear();
            return if noted { Beside::Noted } else { Beside::Lost };
        }
        new.retain_mut(|thread| {
            let reads = machine.reads(thread, next);
            thread.pc += 1;
            reads
        });
        if new.is_empty() {
            Beside::Lost
        } else {
            Beside::Read
        }
    }

    /// Whether this matcher, started again at the place noted last, takes there a set
    /// ([`Renoted`]) from a comparison behind `from`. It then comes to `from` holding what that
    /// new matcher had noted, not what its leaves hold now: a name that one started behind
    /// `from`, where an optional literal that holds the opener came first, would stay there.
    fn takes_a_set_behind(&self, from: usize) -> bool {
        self.renoted.back().is_some_and(|kept| {
            kept.nth + 1 == self.left + self.restarts.len() && self.restarted + kept.until > from
        })
    }

    /// The answer at the edge of the text fed, if no next character can change it: a thread
    /// that has reached the end of the pattern, with none before it still alive.
    fn at_edge(&mut self) -> Option<Option<Match>> {
        self.machine
            .follow(&self.threads, Next::Unknown, self.before, self.at);
        match self.machine.leaves.first() {
            Some(thread) => match self.machine.program[thread.pc] {
                Op::Done(ending) => Some(Some(matched(thread, ending))),
                _ => None,
            },
            None => Some(self.found.take()),
        }
    }

    /// The answer at the end of the text: the first thread to reach the end of the pattern, or
    /// the match found before.
    fn at_end(&mut self) -> Option<Match> {
        self.machine
            .follow(&self.threads, Next::Known(None), self.before, self.at);
        let done =
            self.machine
                .leaves
                .iter()
                .find_map(|thread| match self.machine.program[thread.pc] {
                    Op::Done(ending) => Some(matched(thread, ending)),
                    _ => None,
                });
        done.or_else(|| self.found.take())
    }
}

fn matched(thread: &Thread, ending: Option<usize>) -> Match {
    Match {
        end: thread.end,
        ending,
        spans: thread.spans,
    }
}

/// A pattern searched for by where its match ends.
///
/// Fed a text as it arrives, a search starts the pattern at every place of it, and says, for the
/// text fed so far, where the earliest match that ends exactly at its end starts, given the
/// character that comes next, which a `\b` at the end reads. That is the start Python's `regex`
/// module gives when it searches the text for the pattern followed by what comes next (under
/// `DOTALL`, with that next part matched where the text ends): a region whose closing pattern is
/// text before a marker (`</function>\s*` before `</tool_call>`) closes at the marker only where
/// that text ends right at it, and the search says where it began. Of two matches ending there the
/// one that starts first wins, as a search tries the places in order; which of the pattern's
/// alternatives took the bytes does not matter, so nothing is captured.
///
/// Every thread keeps the place it started at. Of two threads at one place in the pattern only
/// the one that started first is kept, since they would go on alike: so the search reads each
/// character once and holds one thread per place in the pattern, whatever the text's length. A
/// match longer than the cap, [`HOLD_CAP`] by default, is none: its threads are dropped once the
/// text has run past it.
#[derive(Clone, Debug)]
pub struct Suffix<'p> {
    machine: Machine<'p>,
    cap: Option<usize>,
    /// Bytes read so far.
    at: usize,
    /// The character before `at`; at the start, the one before the text.
    before: Option<char>,
    /// The threads alive at `at`, the earliest started first.
    threads: Vec<Thread>,
    /// Room the threads reuse.
    spare: Vec<Thread>,
}

impl<'p> Suffix<'p> {
    /// A search for `pattern` over a text whose first byte follows `before` (`None` at the start
    /// of the output), with `word` the class `\b` reads. A match is at most [`HOLD_CAP`] bytes.
    pub fn new(pattern: &'p Pattern, word: &'p Class, before: Option<char>) -> Self {
        Self {
            machine: Machine::new(compile(pattern, &[]), word),
            cap: Some(HOLD_CAP),
            at: 0,
            before,
            threads: Vec::new(),
            spare: Vec::new(),
        }
    }

    /// The same search, its matches at most `cap` bytes, or of any length with `None`.
    #[must_use]
    pub fn hold_cap(mut self, cap: Option<usize>) -> Self {
        self.cap = cap;
        self
    }

    /// Append the next bytes of the text.
    pub fn feed(&mut self, text: &str) {
        for next in text.chars() {
            self.threads.push(Thread::at_start(self.at));
            self.machine
                .follow(&self.threads, Next::Known(Some(next)), self.before, self.at);
            let mut alive = std::mem::take(&mut self.spare);
            alive.clear();
            let read = self.at + next.len_utf8();
            let oldest = self.cap.map_or(0, |cap| read.saturating_sub(cap));
            for thread in &self.machine.leaves {
                // A thread at a match has nothing more to read; one that would make the match
                // longer than the cap is no match.
                if thread.start >= oldest && self.machine.reads(thread, next) {
                    alive.push(Thread {
                        pc: thread.pc + 1,
                        ..*thread
                    });
                }
            }
            self.spare = std::mem::replace(&mut self.threads, alive);
            self.at = read;
            self.before = Some(next);
        }
    }

    /// Where the earliest match that ends at the end of the text fed so far starts, in bytes of
    /// that text, when `next` comes after it (`None`: the text ends there). A search may be asked
    /// again after more bytes.
    pub fn start(&mut self, next: Option<char>) -> Option<usize> {
        let mut threads = std::mem::take(&mut self.spare);
        threads.clear();
        threads.extend_from_slice(&self.threads);
        threads.push(Thread::at_start(self.at));
        self.machine
            .follow(&threads, Next::Known(next), self.before, self.at);
        self.spare = threads;
        self.machine
            .leaves
            .iter()
            .find(|thread| matches!(self.machine.program[thread.pc], Op::Done(_)))
            .map(|thread| thread.start)
    }
}

/// Whether some way through `pattern` reads every character of `text`, priorities aside: from the
/// pattern's start, or, `anywhere`, from any place inside it, as a match that began before the
/// text would. `before` is the character before the text, which a `\b` reads.
pub(crate) fn reads_through(
    pattern: &Pattern,
    word: &Class,
    before: Option<char>,
    text: &str,
    anywhere: bool,
) -> bool {
    let mut machine = Machine::new(compile(pattern, &[]), word);
    let starts = if anywhere { machine.program.len() } else { 1 };
    let mut threads: Vec<Thread> = (0..starts)
        .map(|pc| Thread {
            pc,
            ..Thread::at_start(0)
        })
        .collect();
    let (mut at, mut before) = (0, before);
    for next in text.chars() {
        machine.follow(&threads, Next::Known(Some(next)), before, at);
        threads = machine
            .leaves
            .iter()
            .filter(|thread| machine.reads(thread, next))
            .map(|thread| Thread {
                pc: thread.pc + 1,
                ..*thread
            })
            .collect();
        if threads.is_empty() {
            return false;
        }
        at += next.len_utf8();
        before = Some(next);
    }
    true
}

/// The program for `pattern` and its `ends`: the pattern, then each end in turn, its consumed part,
/// the mark, the part looked ahead at and the match. Room for it is counted first, so the program
/// is written into room asked for once.
fn compile<'p>(pattern: &'p Pattern, ends: &'p [End]) -> Vec<Op<'p>> {
    let mut program = Vec::with_capacity(length(pattern, ends));
    emit(&mut program, &pattern.0);
    if ends.is_empty() {
        program.extend([Op::Mark, Op::Done(None)]);
        return program;
    }
    for (index, end) in ends.iter().enumerate() {
        let split = (index + 1 < ends.len()).then(|| {
            program.push(Op::Jump(0));
            program.len() - 1
        });
        emit(&mut program, &end.consume.0);
        program.push(Op::Mark);
        emit(&mut program, &end.ahead.0);
        program.push(Op::Done(Some(index)));
        if let Some(split) = split {
            program[split] = Op::Split(split + 1, program.len());
        }
    }
    program
}

/// The room [`compile`] asks for `pattern` and its `ends`, in instructions: as many as it writes,
/// and more where a literal holds a character of more than one byte (see [`emitted`]).
fn length(pattern: &Pattern, ends: &[End]) -> usize {
    let closing = match ends.len() {
        // The mark and the match.
        0 => 2,
        // The mark and the match of each end, and the split before every end but the last.
        ends => 3 * ends - 1,
    };
    let ends: usize = ends
        .iter()
        .map(|end| emitted(&end.consume.0) + emitted(&end.ahead.0))
        .sum();
    emitted(&pattern.0) + ends + closing
}

/// The room [`emit`] needs for `atoms`, in instructions. A literal is counted by its bytes, so no
/// text is read: that is its count of instructions where it is ASCII, and more by the bytes a
/// character takes beyond its first where it is not.
fn emitted(atoms: &[Atom]) -> usize {
    atoms
        .iter()
        .map(|atom| match atom {
            Atom::Lit(text) => text.len(),
            Atom::Maybe(text) => 1 + text.len(),
            Atom::Boundary => 1,
            Atom::Run {
                min, max, capture, ..
            } => {
                let more = match max {
                    None => 3,
                    Some(max) => 2 * usize::from(max.saturating_sub(*min)),
                };
                usize::from(*min) + more + 2 * usize::from(capture.is_some())
            }
        })
        .sum()
}

fn emit<'p>(program: &mut Vec<Op<'p>>, atoms: &'p [Atom]) {
    for atom in atoms {
        match atom {
            Atom::Lit(text) => program.extend(text.chars().map(Op::Char)),
            Atom::Maybe(text) => {
                let split = program.len();
                program.push(Op::Jump(0));
                program.extend(text.chars().map(Op::Char));
                program[split] = Op::Split(split + 1, program.len());
            }
            Atom::Boundary => program.push(Op::Boundary),
            Atom::Run {
                class,
                min,
                max,
                greedy,
                capture,
            } => {
                let slot = capture.map(slot_index);
                if let Some(slot) = slot {
                    program.push(Op::Open(slot));
                }
                program.extend((0..*min).map(|_| Op::Class(class)));
                let choose = |take: usize, leave: usize| {
                    if *greedy {
                        Op::Split(take, leave)
                    } else {
                        Op::Split(leave, take)
                    }
                };
                match max {
                    None => {
                        let split = program.len();
                        program.extend([Op::Jump(0), Op::Class(class), Op::Jump(split)]);
                        program[split] = choose(split + 1, program.len());
                    }
                    Some(max) => {
                        // Where the run is left is known before its choices are written.
                        let after = program.len() + 2 * usize::from(max.saturating_sub(*min));
                        for _ in *min..*max {
                            let split = program.len();
                            program.extend([choose(split + 1, after), Op::Class(class)]);
                        }
                    }
                }
                if let Some(slot) = slot {
                    program.push(Op::Close(slot));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(text: &str) -> Atom {
        Atom::Lit(text.into())
    }

    fn run(class: &Class, min: u16, max: Option<u16>, greedy: bool) -> Atom {
        Atom::Run {
            class: class.clone(),
            min,
            max,
            greedy,
            capture: None,
        }
    }

    fn captured(slot: Slot, class: &Class, min: u16, max: Option<u16>, greedy: bool) -> Atom {
        Atom::Run {
            class: class.clone(),
            min,
            max,
            greedy,
            capture: Some(slot),
        }
    }

    fn pattern(atoms: impl IntoIterator<Item = Atom>) -> Pattern {
        Pattern(atoms.into_iter().collect())
    }

    fn word() -> Class {
        Class::new([('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')], false)
    }

    fn space() -> Class {
        Class::new([('\t', '\r'), (' ', ' ')], false)
    }

    fn none_of(chars: &str) -> Class {
        Class::new(chars.chars().map(|c| (c, c)), true)
    }

    fn end(consume: impl IntoIterator<Item = Atom>, ahead: impl IntoIterator<Item = Atom>) -> End {
        End {
            consume: pattern(consume),
            ahead: pattern(ahead),
        }
    }

    /// The verdict for `text` fed whole, cut once at every place, and a character at a time, then
    /// finished: one verdict, whatever the cuts, which this returns. A verdict given before the end
    /// must be the final one.
    fn verdict(pattern: &Pattern, ends: &[End], before: Option<char>, text: &str) -> Verdict {
        let word = word();
        let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).skip(1).collect();
        let mut plans: Vec<Vec<usize>> = vec![vec![], starts.clone()];
        plans.extend(starts.iter().map(|&cut| vec![cut]));
        let mut verdicts = plans.iter().map(|cuts| {
            let mut matcher = Matcher::new(pattern, ends, &word, before);
            let mut decided: Option<Verdict> = None;
            let mut from = 0;
            for &cut in cuts.iter().chain([&text.len()]) {
                let said = matcher.feed(&text[from..cut]);
                from = cut;
                if let Some(earlier) = &decided {
                    assert_eq!(&said, earlier, "a verdict stays, cut at {cuts:?}");
                } else if said != Verdict::Pending {
                    decided = Some(said);
                }
            }
            let last = matcher.finish();
            if let Some(earlier) = decided {
                assert_eq!(last, earlier, "a verdict stays, cut at {cuts:?}");
            }
            assert_eq!(matcher.held(), text, "every byte is held, cut at {cuts:?}");
            last
        });
        let first = verdicts.next().expect("the whole text is one plan");
        for (other, cuts) in verdicts.zip(plans.iter().skip(1)) {
            assert_eq!(other, first, "cut at {cuts:?}");
        }
        first
    }

    fn matched(verdict: Verdict) -> Match {
        match verdict {
            Verdict::Matched(found) => found,
            other => panic!("expected a match, got {other:?}"),
        }
    }

    #[test]
    fn a_literal_is_decided_by_its_last_character_or_its_first_wrong_one() {
        let tag = pattern([lit("<a>")]);
        let word = word();
        let mut matcher = Matcher::new(&tag, &[], &word, None);
        assert_eq!(matcher.feed("<a"), Verdict::Pending);
        let found = matched(matcher.feed(">tail"));
        assert_eq!(found.end(), 3);
        assert_eq!(
            &matcher.held()[found.end()..],
            "tail",
            "what follows the match is held"
        );
        let mut matcher = Matcher::new(&tag, &[], &word, None);
        assert_eq!(matcher.feed("<b"), Verdict::NoMatch);
        assert_eq!(
            matcher.feed("more"),
            Verdict::NoMatch,
            "fed past its answer"
        );
        assert_eq!(matcher.into_held(), "<bmore", "and every byte kept");
        assert_eq!(
            verdict(&tag, &[], None, "<a"),
            Verdict::NoMatch,
            "cut short"
        );
    }

    #[test]
    fn a_greedy_run_waits_for_the_character_after_it() {
        let name = pattern([captured(Slot::Name, &word(), 1, None, true)]);
        let word = word();
        let mut matcher = Matcher::new(&name, &[], &word, Some(':'));
        assert_eq!(matcher.feed("get"), Verdict::Pending);
        assert_eq!(matcher.feed("_weather"), Verdict::Pending);
        let found = matched(matcher.feed("{"));
        assert_eq!((found.end(), found.span(Slot::Name)), (11, Some(0..11)));
        assert_eq!(found.span(Slot::Key), None);
        let found = matched(verdict(&name, &[], Some(':'), "get"));
        assert_eq!(
            found.span(Slot::Name),
            Some(0..3),
            "the end of the text ends the run"
        );
        assert_eq!(verdict(&name, &[], Some(':'), "{"), Verdict::NoMatch);
    }

    #[test]
    fn greedy_and_lazy_runs_split_the_text_as_backtracking_does() {
        let word = word();
        let greedy = pattern([
            captured(Slot::Name, &word, 1, None, true),
            captured(Slot::Key, &word, 0, None, true),
        ]);
        let found = matched(verdict(&greedy, &[], None, "abc"));
        assert_eq!(
            (found.span(Slot::Name), found.span(Slot::Key)),
            (Some(0..3), Some(3..3))
        );
        let lazy = pattern([
            captured(Slot::Name, &word, 1, None, false),
            captured(Slot::Key, &word, 0, None, true),
        ]);
        let found = matched(verdict(&lazy, &[], None, "abc"));
        assert_eq!(
            (found.span(Slot::Name), found.span(Slot::Key)),
            (Some(0..1), Some(1..3))
        );
        let to_close = |greedy: bool| pattern([run(&Class::any(), 0, None, greedy), lit("</a>")]);
        let text = "x</a>y</a>z";
        assert_eq!(matched(verdict(&to_close(false), &[], None, text)).end(), 5);
        assert_eq!(matched(verdict(&to_close(true), &[], None, text)).end(), 10);
        let lazy = to_close(false);
        let mut matcher = Matcher::new(&lazy, &[], &word, None);
        assert_eq!(
            matched(matcher.feed("x</a>")).end(),
            5,
            "a lazy run decides at once"
        );
        let greedy = to_close(true);
        let mut matcher = Matcher::new(&greedy, &[], &word, None);
        assert_eq!(
            matcher.feed(text),
            Verdict::Pending,
            "a later close may still come"
        );
        assert_eq!(matched(matcher.finish()).end(), 10);
    }

    #[test]
    fn a_run_that_takes_too_much_gives_back_what_the_rest_needs() {
        let word = word();
        let a = Class::new([('a', 'a')], false);
        let bounded = |greedy: bool| pattern([run(&a, 2, Some(3), greedy), lit("a")]);
        assert_eq!(matched(verdict(&bounded(true), &[], None, "aaaa")).end(), 4);
        assert_eq!(matched(verdict(&bounded(true), &[], None, "aaa")).end(), 3);
        assert_eq!(
            matched(verdict(&bounded(false), &[], None, "aaaa")).end(),
            3
        );
        assert_eq!(verdict(&bounded(true), &[], None, "aa"), Verdict::NoMatch);
        let lines = pattern([run(&space(), 0, None, true), lit("\n<v>")]);
        assert_eq!(matched(verdict(&lines, &[], None, " \n\n<v>")).end(), 6);
        let exact = pattern([run(&word, 2, Some(2), true)]);
        assert_eq!(matched(verdict(&exact, &[], None, "abc")).end(), 2);
    }

    #[test]
    fn an_optional_literal_is_taken_before_it_is_skipped() {
        let word = word();
        let maybe = pattern([Atom::Maybe("ab".into()), lit("a")]);
        assert_eq!(matched(verdict(&maybe, &[], None, "aba")).end(), 3);
        assert_eq!(matched(verdict(&maybe, &[], None, "ac")).end(), 1);
        assert_eq!(
            matched(verdict(&maybe, &[], None, "ab")).end(),
            1,
            "taken, then given up"
        );
        let mut matcher = Matcher::new(&maybe, &[], &word, None);
        assert_eq!(
            matcher.feed("a"),
            Verdict::Pending,
            "the optional `ab` may be coming"
        );
        assert_eq!(matched(matcher.feed("c")).end(), 1);
    }

    #[test]
    fn a_word_boundary_at_the_edge_of_the_text_waits_for_the_next_character() {
        let attribute = pattern([
            Atom::Boundary,
            run(&none_of(">"), 0, None, false),
            Atom::Boundary,
            lit("k=\""),
            captured(Slot::Key, &none_of("\""), 1, None, true),
            lit("\">"),
        ]);
        let word = word();
        let mut matcher = Matcher::new(&attribute, &[], &word, Some('a'));
        assert_eq!(
            matcher.feed(" "),
            Verdict::Pending,
            "after a space, a word may begin: the boundary is not false"
        );
        let found = matched(matcher.feed("k=\"x\">"));
        assert_eq!((found.end(), found.span(Slot::Key)), (7, Some(4..5)));
        assert_eq!(
            verdict(&attribute, &[], Some('a'), "k=\"x\">"),
            Verdict::NoMatch,
            "no boundary between two word characters"
        );
        let found = matched(verdict(&attribute, &[], None, "k=\"x\">"));
        assert_eq!(
            found.end(),
            6,
            "the start of the output is no word character"
        );
        let found = matched(verdict(&attribute, &[], Some('a'), " id=1 k=\"x\">"));
        assert_eq!(found.span(Slot::Key), Some(9..10));
        let at_end = pattern([lit("a"), Atom::Boundary]);
        let mut matcher = Matcher::new(&at_end, &[], &word, None);
        assert_eq!(matcher.feed("a"), Verdict::Pending);
        assert_eq!(
            matched(matcher.finish()).end(),
            1,
            "the end of the text is no word character"
        );
    }

    #[test]
    fn a_match_waits_for_every_alternative_before_it_and_no_other() {
        let word = word();
        // The greedy run's longer match comes first: `ab` waits for what follows it.
        let longest = pattern([
            captured(Slot::Name, &word, 1, None, true),
            Atom::Maybe("!".into()),
        ]);
        let mut matcher = Matcher::new(&longest, &[], &word, None);
        assert_eq!(matcher.feed("ab"), Verdict::Pending);
        let found = matched(matcher.feed("!x"));
        assert_eq!((found.end(), found.span(Slot::Name)), (3, Some(0..2)));
        // The lazy run's shorter match comes first: decided without the character after it.
        let shortest = pattern([captured(Slot::Name, &word, 1, None, false), lit(">")]);
        let mut matcher = Matcher::new(&shortest, &[], &word, None);
        assert_eq!(matched(matcher.feed("ab>")).end(), 3);
        // A match found early stands once the alternatives before it die.
        let mut matcher = Matcher::new(&longest, &[], &word, None);
        assert_eq!(matcher.feed("ab"), Verdict::Pending);
        assert_eq!(matched(matcher.feed(" ")).end(), 2);
    }

    #[test]
    fn past_the_cap_an_undecided_pattern_is_no_match() {
        let word = word();
        let name = pattern([captured(Slot::Name, &word, 1, None, true)]);
        let mut matcher = Matcher::new(&name, &[], &word, None).hold_cap(Some(8));
        assert_eq!(
            matcher.feed("abcdefgh"),
            Verdict::Pending,
            "eight bytes are held"
        );
        assert_eq!(
            matcher.feed("i"),
            Verdict::NoMatch,
            "the ninth is past the cap"
        );
        let mut matcher = Matcher::new(&name, &[], &word, None).hold_cap(Some(8));
        assert_eq!(
            matched(matcher.feed("abcdefgh(")).end(),
            8,
            "decided by the character after the cap, which it does not take"
        );
        let long = "a".repeat(HOLD_CAP + 1);
        let mut matcher = Matcher::new(&name, &[], &word, None);
        assert_eq!(matcher.feed(&long[..HOLD_CAP]), Verdict::Pending);
        assert_eq!(
            matcher.feed(&long[HOLD_CAP..]),
            Verdict::NoMatch,
            "the default cap"
        );
        let mut matcher = Matcher::new(&name, &[], &word, None).hold_cap(None);
        assert_eq!(matcher.feed(&long), Verdict::Pending, "no cap");
        assert_eq!(matched(matcher.finish()).end(), HOLD_CAP + 1);
    }

    #[test]
    fn a_value_ends_at_the_first_end_that_matches_with_or_without_a_lookahead() {
        let word = word();
        let parameter = pattern([
            lit("<k="),
            captured(Slot::Key, &word, 1, None, true),
            lit(">"),
            captured(Slot::Value, &Class::any(), 0, None, false),
        ]);
        let ends = [end([lit("</k>")], []), end([], [lit("<k=")])];
        let found = matched(verdict(&parameter, &ends, None, "<k=a>1</k>"));
        assert_eq!(found.end(), 10);
        assert_eq!(found.ending(), Some(0));
        assert_eq!(
            (found.span(Slot::Key), found.span(Slot::Value)),
            (Some(3..4), Some(5..6))
        );
        let text = "<k=a>1<k=b>2</k>";
        let found = matched(verdict(&parameter, &ends, None, text));
        assert_eq!(
            found.ending(),
            Some(1),
            "the next tag comes first, so it ends the value"
        );
        assert_eq!((found.end(), found.span(Slot::Value)), (6, Some(5..6)));
        assert_eq!(
            &text[found.end()..],
            "<k=b>2</k>",
            "the lookahead is not taken"
        );
        let mut matcher = Matcher::new(&parameter, &ends, &word, None);
        assert_eq!(
            matcher.feed("<k=a>1<k"),
            Verdict::Pending,
            "`<k` may begin the next tag"
        );
        assert_eq!(matched(matcher.feed("=b")).end(), 6);
        let mut matcher = Matcher::new(&parameter, &ends, &word, None);
        assert_eq!(
            matcher.feed("<k=a>1<kx"),
            Verdict::Pending,
            "not a tag: still the value"
        );
        assert_eq!(matched(matcher.feed("</k>")).span(Slot::Value), Some(5..9));
        assert_eq!(
            verdict(&parameter, &ends, None, "<k=a>1"),
            Verdict::NoMatch,
            "a value that never ends is no parameter"
        );
        let trimmed = pattern([
            lit("<k="),
            captured(Slot::Key, &word, 1, None, true),
            lit(">"),
            run(&space(), 0, None, true),
            captured(Slot::Value, &Class::any(), 0, None, false),
        ]);
        let spaced = [end([run(&space(), 0, None, true), lit("</k>")], [])];
        let found = matched(verdict(&trimmed, &spaced, None, "<k=a>\n 1 2 \n</k>"));
        assert_eq!(
            found.span(Slot::Value),
            Some(7..10),
            "the whitespace around the value is the tag's"
        );
    }

    #[test]
    fn of_two_ends_at_one_place_the_first_in_the_list_wins() {
        let value = pattern([captured(Slot::Value, &Class::any(), 0, None, false)]);
        let close_first = [end([lit("</k>")], []), end([], [lit("</")])];
        let found = matched(verdict(&value, &close_first, None, "1</k>"));
        assert_eq!((found.ending(), found.end()), (Some(0), 5));
        let ahead_first = [end([], [lit("</")]), end([lit("</k>")], [])];
        let found = matched(verdict(&value, &ahead_first, None, "1</k>"));
        assert_eq!((found.ending(), found.end()), (Some(0), 1));
    }

    #[test]
    fn an_empty_pattern_matches_where_it_starts() {
        let word = word();
        let empty = Pattern::default();
        let mut matcher = Matcher::new(&empty, &[], &word, None);
        assert_eq!(matched(matcher.feed("")).end(), 0);
        assert_eq!(matched(verdict(&empty, &[], None, "abc")).end(), 0);
    }

    #[test]
    fn a_program_is_counted_by_the_bytes_of_its_literals() {
        let name = word();
        let gap = space();
        let patterns = [
            Pattern::default(),
            pattern([lit("<call é"), Atom::Maybe("né".into()), Atom::Boundary]),
            pattern([run(&gap, 0, None, true), run(&gap, 2, None, false)]),
            pattern([
                run(&gap, 0, Some(1), true),
                run(&gap, 2, Some(5), false),
                run(&gap, 3, Some(3), true),
                run(&gap, 4, Some(1), true),
            ]),
            pattern([
                captured(Slot::Name, &name, 1, None, true),
                captured(Slot::Key, &name, 0, Some(3), false),
            ]),
        ];
        let lists = [
            vec![],
            vec![end([lit(">")], [])],
            vec![
                end([run(&gap, 0, None, true), lit("</v>")], []),
                end([], [lit("<v")]),
                end([lit("é")], [run(&gap, 1, Some(2), true)]),
            ],
        ];
        // The bytes the literals of `atoms` take beyond the first of each character.
        let spare = |atoms: &[Atom]| -> usize {
            atoms
                .iter()
                .map(|atom| match atom {
                    Atom::Lit(text) | Atom::Maybe(text) => text.len() - text.chars().count(),
                    Atom::Run { .. } | Atom::Boundary => 0,
                })
                .sum()
        };
        for pattern in &patterns {
            for ends in &lists {
                let beyond = spare(&pattern.0)
                    + ends
                        .iter()
                        .map(|end| spare(&end.consume.0) + spare(&end.ahead.0))
                        .sum::<usize>();
                assert_eq!(
                    length(pattern, ends),
                    compile(pattern, ends).len() + beyond,
                    "{pattern:?} followed by {ends:?}"
                );
            }
        }
    }

    /// The start a search gives for `text` fed whole, cut once at every place, and a character at
    /// a time, asked with `next` after it: one start, whatever the cuts, which this returns.
    fn suffix(
        pattern: &Pattern,
        before: Option<char>,
        text: &str,
        next: Option<char>,
    ) -> Option<usize> {
        let word = word();
        let starts: Vec<usize> = text.char_indices().map(|(at, _)| at).skip(1).collect();
        let mut plans: Vec<Vec<usize>> = vec![vec![], starts.clone()];
        plans.extend(starts.iter().map(|&cut| vec![cut]));
        let mut found = plans.iter().map(|cuts| {
            let mut search = Suffix::new(pattern, &word, before);
            let mut from = 0;
            for &cut in cuts.iter().chain([&text.len()]) {
                search.feed(&text[from..cut]);
                from = cut;
            }
            let start = search.start(next);
            assert_eq!(
                search.start(next),
                start,
                "asking again gives the same start"
            );
            start
        });
        let first = found.next().expect("the whole text is one plan");
        for (other, cuts) in found.zip(plans.iter().skip(1)) {
            assert_eq!(other, first, "cut at {cuts:?}");
        }
        first
    }

    #[test]
    fn a_search_finds_the_earliest_start_of_a_match_that_ends_at_the_end() {
        let trailer = pattern([lit("</f>"), run(&space(), 0, None, true)]);
        assert_eq!(suffix(&trailer, None, "x</f>\n", Some('<')), Some(1));
        assert_eq!(suffix(&trailer, None, "x</f>", Some('<')), Some(1));
        assert_eq!(
            suffix(&trailer, None, "</f> \n</f>\n", Some('<')),
            Some(6),
            "the first close is followed by more than whitespace"
        );
        assert_eq!(suffix(&trailer, None, "</f>x", Some('<')), None);
        assert_eq!(suffix(&trailer, None, "", Some('<')), None);
        let spaces = pattern([run(&space(), 0, None, true)]);
        assert_eq!(
            suffix(&spaces, None, "ab \n ", None),
            Some(2),
            "the run's earliest start"
        );
        assert_eq!(
            suffix(&spaces, None, "ab", None),
            Some(2),
            "an empty match ends where it starts"
        );
        let lazy = pattern([lit("<"), run(&Class::any(), 0, None, false), lit(">")]);
        assert_eq!(
            suffix(&lazy, None, "<a> <b>", Some('!')),
            Some(0),
            "a lazy run may still take what a match needs to end here"
        );
    }

    #[test]
    fn a_word_boundary_at_the_end_of_a_search_reads_what_comes_next() {
        let word = word();
        let ends_a_word = pattern([captured(Slot::Name, &word, 1, None, true), Atom::Boundary]);
        assert_eq!(suffix(&ends_a_word, None, "ab", Some('<')), Some(0));
        assert_eq!(suffix(&ends_a_word, None, "ab", None), Some(0));
        assert_eq!(
            suffix(&ends_a_word, None, "ab", Some('c')),
            None,
            "the word goes on"
        );
        let starts_a_word = pattern([Atom::Boundary, lit("x")]);
        assert_eq!(suffix(&starts_a_word, Some('a'), "x", None), None);
        assert_eq!(suffix(&starts_a_word, Some(' '), "x", None), Some(0));
        assert_eq!(suffix(&starts_a_word, None, "ax", None), None);
        assert_eq!(suffix(&starts_a_word, None, " x", None), Some(1));
    }

    #[test]
    fn a_pattern_reads_through_a_text_from_its_start_or_from_inside_it() {
        let word = word();
        let trailer = pattern([lit("</f>"), run(&space(), 0, None, true)]);
        assert!(reads_through(&trailer, &word, None, "</f> \n", false));
        assert!(!reads_through(&trailer, &word, None, "f>", false));
        assert!(
            reads_through(&trailer, &word, None, "f>", true),
            "from inside its literal"
        );
        assert!(!reads_through(&trailer, &word, None, "</k>", true));
        assert!(!reads_through(&trailer, &word, None, "</f>x", true));
        let skipping = pattern([run(&Class::any(), 0, None, false), lit("</f>")]);
        assert!(reads_through(&skipping, &word, None, "</k>", false));
        let starts_a_word = pattern([Atom::Boundary, lit("x")]);
        assert!(!reads_through(&starts_a_word, &word, Some('a'), "x", false));
        assert!(reads_through(&starts_a_word, &word, Some(' '), "x", false));
    }

    #[test]
    fn a_search_drops_a_match_longer_than_its_cap() {
        let word = word();
        let tail = pattern([lit("<"), run(&word, 0, None, true)]);
        let mut search = Suffix::new(&tail, &word, None).hold_cap(Some(4));
        search.feed("<abc");
        assert_eq!(search.start(None), Some(0), "four bytes");
        search.feed("d");
        assert_eq!(search.start(None), None, "five are past the cap");
        let mut search = Suffix::new(&tail, &word, None).hold_cap(None);
        search.feed(
            &"<".to_string()
                .chars()
                .chain("a".repeat(HOLD_CAP).chars())
                .collect::<String>(),
        );
        assert_eq!(search.start(None), Some(0), "no cap");
        let mut search = Suffix::new(&tail, &word, None);
        search.feed(
            &"<".to_string()
                .chars()
                .chain("a".repeat(HOLD_CAP).chars())
                .collect::<String>(),
        );
        assert_eq!(search.start(None), None, "the default cap");
    }

    #[test]
    fn characters_of_any_width_are_read_whole() {
        let word = Class::new(
            [
                ('a', 'z'),
                ('\u{0301}', '\u{0301}'),
                ('\u{4E00}', '\u{9FFF}'),
            ],
            false,
        );
        let name = pattern([captured(Slot::Name, &word, 1, None, true), lit("\u{1F600}")]);
        let text = "e\u{0301}\u{4E2D}\u{1F600}!";
        let mut matcher = Matcher::new(&name, &[], &word, None);
        let mut found = Verdict::Pending;
        for (at, c) in text.char_indices() {
            if found == Verdict::Pending {
                found = matcher.feed(&text[at..at + c.len_utf8()]);
            }
        }
        let found = matched(found);
        assert_eq!((found.end(), found.span(Slot::Name)), (10, Some(0..6)));
    }

    /// The text a matcher of [`named`] starts after in the cases below.
    const OPENER: &str = "<call";

    /// A header that skips other attributes and captures a name
    /// (`\b[^>]*?\bname="(?P<name>[^"]+)">`): undecided until a `>` comes.
    fn named() -> Pattern {
        pattern([
            Atom::Boundary,
            run(&none_of(">"), 0, None, false),
            Atom::Boundary,
            lit("name=\""),
            captured(Slot::Name, &none_of("\""), 1, None, true),
            lit("\">"),
        ])
    }

    /// A matcher of `pattern` right after [`OPENER`], holding `cap` bytes.
    fn after_opener<'p>(pattern: &'p Pattern, word: &'p Class, cap: usize) -> Matcher<'p> {
        Matcher::new(pattern, &[], word, OPENER.chars().next_back()).hold_cap(Some(cap))
    }

    /// Feeds `pieces` to a matcher after the opener, the opener among them as one, and starts it
    /// again whenever it fails and can. After every step it must say what a new matcher fed the
    /// text it holds says, and no byte may be lost. Returns how often it started again.
    fn started_again(pattern: &Pattern, pieces: &[&str], cap: usize) -> usize {
        let word = word();
        let said_new = |held: &str| after_opener(pattern, &word, cap).feed(held);
        let mut matcher = after_opener(pattern, &word, cap);
        let mut count = 0;
        for (fed, piece) in pieces.iter().enumerate() {
            let mut said = if *piece == OPENER {
                matcher.feed_opener(piece)
            } else {
                matcher.feed(piece)
            };
            while said == Verdict::NoMatch {
                let whole = matcher.held().to_string();
                let Some(before) = matcher.restart() else {
                    break;
                };
                count += 1;
                assert!(before.ends_with(OPENER), "{pieces:?}: it starts behind one");
                assert_eq!(
                    before + matcher.held(),
                    whole,
                    "{pieces:?}: every byte stays"
                );
                said = matcher.feed("");
            }
            assert_eq!(
                said,
                said_new(matcher.held()),
                "{pieces:?} with a cap of {cap}, after piece {fed}"
            );
            if matches!(said, Verdict::Matched(_)) {
                break;
            }
        }
        if matcher.feed("") == Verdict::Pending {
            let mut new = after_opener(pattern, &word, cap);
            new.feed(matcher.held());
            assert_eq!(matcher.finish(), new.finish(), "{pieces:?}: at the end");
        }
        count
    }

    /// [`started_again`] over every row of up to six of `alphabet`'s pieces, under a cap the
    /// openers pass, one a header passes and one nothing here passes. Returns how often the rows
    /// started again.
    fn started_again_in_rows(pattern: &Pattern, alphabet: [&str; 6]) -> usize {
        let mut count = 0;
        for length in 1..=6_u32 {
            for row in 0..alphabet.len().pow(length) {
                let pieces: Vec<&str> = (0..length)
                    .map(|place| alphabet[row / alphabet.len().pow(place) % alphabet.len()])
                    .collect();
                for cap in [OPENER.len() + 1, 2 * OPENER.len() + 2, 64] {
                    count += started_again(pattern, &pieces, cap);
                }
            }
        }
        count
    }

    #[test]
    fn a_matcher_started_again_is_the_one_a_new_matcher_fed_the_rest_would_be() {
        // The opener stands after other attributes (a place to start again), inside the name and
        // behind a header that ended (none).
        let alphabet = [OPENER, " ", "id=\"7\" ", "name=\"", "n", "\">"];
        // A run counts 19,063.
        let count = started_again_in_rows(&named(), alphabet);
        assert!(count > 10_000, "the cases start again: {count} times");
    }

    #[test]
    fn a_header_that_begins_with_a_captured_run_starts_again_a_character_behind_its_opener() {
        // The opener written again is name characters. Behind it a new matcher stands at the
        // name's first character and this one inside the name; one character on both stand inside
        // it, this one with a name that began earlier. Started again, its name begins where the
        // new one's does.
        let name = pattern([captured(Slot::Name, &none_of(">"), 1, None, true), lit(">")]);
        let again = started_again(&name, &[OPENER, OPENER, OPENER, "x>"], 8);
        assert_eq!(again, 2, "behind the second opener and behind the third");

        // The same with anything skipped behind the name, in every row: a blank ends the name,
        // and the opener comes whole or in two parts.
        let name_led = pattern([
            captured(Slot::Name, &none_of(" >"), 1, None, true),
            run(&none_of(""), 0, None, false),
            lit(">"),
        ]);
        // A run counts 16,330.
        let count = started_again_in_rows(&name_led, [OPENER, "n", " ", ">", "<", "call"]);
        assert!(count > 1_000, "the cases start again: {count} times");
    }

    #[test]
    fn a_matcher_starts_again_behind_the_first_opener_it_stood_at_as_a_new_one() {
        let (word, named) = (word(), named());
        let mut matcher = after_opener(&named, &word, 12);
        assert_eq!(matcher.restart(), None, "no answer yet: nothing moves");
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.restart(), None, "still no answer");
        assert_eq!(
            matcher.feed_opener(OPENER),
            Verdict::NoMatch,
            "the thirteenth byte is past the cap"
        );
        // Behind the first opener: the cap is counted from there, so the two openers after it
        // are held again, and the header that follows them is read.
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        assert_eq!(matcher.held(), "<call<call");
        assert_eq!(matcher.feed(""), Verdict::Pending);
        assert_eq!(
            matcher.feed_opener(OPENER),
            Verdict::NoMatch,
            "past the cap again"
        );
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        assert_eq!(matcher.restart(), None, "the answer is open again");
        // The header that comes at last is past the cap behind two openers and behind one, and
        // is read behind none: its places are those of the text that is left.
        assert_eq!(matcher.feed(" name=\"n\">rest"), Verdict::NoMatch);
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        assert_eq!(matcher.feed(""), Verdict::NoMatch);
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        let found = matched(matcher.feed(""));
        assert_eq!(matcher.held(), " name=\"n\">rest");
        assert_eq!((found.end(), found.span(Slot::Name)), (10, Some(7..8)));
        assert_eq!(matcher.restart(), None, "a match does not move");

        // Inside the name the opener is the name's text: the matcher that fails there has no
        // place to start again, and keeps every byte.
        let mut matcher = after_opener(&named, &word, 12);
        assert_eq!(matcher.feed(" name=\"a"), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::NoMatch);
        assert_eq!(matcher.restart(), None);
        assert_eq!(matcher.held(), " name=\"a<call");

        // A wrong byte fails the matcher started again at once, as it fails a new one.
        let mut matcher = after_opener(&named, &word, 64);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.feed(">"), Verdict::NoMatch);
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        assert_eq!(matcher.feed(""), Verdict::NoMatch);
        assert_eq!(matcher.restart(), None);
        assert_eq!(matcher.held(), ">");
    }

    #[test]
    fn a_header_that_has_closed_its_name_starts_again_with_the_name_of_the_new_one() {
        // A header that has closed its name skips the opener written again and the name behind
        // it. Behind that name and its blank a new matcher stands at the same instructions with
        // its own name noted, where this one holds the name it closed long before: started
        // again, it holds the new one's.
        let name_led = pattern([
            captured(Slot::Name, &none_of(" >"), 1, None, true),
            run(&none_of(""), 0, None, false),
            lit(">"),
        ]);
        let word = word();
        let mut matcher = after_opener(&name_led, &word, 10);
        assert_eq!(matcher.feed("a "), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(
            matcher.feed("bc x"),
            Verdict::NoMatch,
            "the eleventh byte is past the cap"
        );
        assert_eq!(matcher.restart().as_deref(), Some("a <call"));
        assert_eq!(matcher.held(), "bc x");
        let found = matched(matcher.feed(">"));
        assert_eq!((found.end(), found.span(Slot::Name)), (5, Some(0..2)));

        // The name that is open when the cap comes was opened behind the place the two were
        // compared at: it stays, and only the older name is the new one's.
        let two_names = pattern([
            captured(Slot::Name, &none_of(" >"), 1, None, true),
            lit(" "),
            run(&none_of(""), 0, None, false),
            lit("="),
            captured(Slot::Key, &none_of(" >"), 1, None, true),
            lit(">"),
        ]);
        let mut matcher = after_opener(&two_names, &word, 11);
        assert_eq!(matcher.feed("a "), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.feed("bc =k"), Verdict::NoMatch);
        assert_eq!(matcher.restart().as_deref(), Some("a <call"));
        let found = matched(matcher.feed("ey>"));
        assert_eq!(matcher.held(), "bc =key>");
        assert_eq!(
            (found.span(Slot::Name), found.span(Slot::Key)),
            (Some(0..2), Some(4..7))
        );
    }

    #[test]
    fn a_header_that_holds_a_name_open_starts_again_once_that_name_has_ended() {
        // The opener written again is the text of the name this header holds open, and a new
        // matcher behind it has no such name: the two stand alike only when the older name has
        // ended at the next quote, however far behind the opener that is.
        let (word, named) = (word(), named());
        let mut matcher = after_opener(&named, &word, 64);
        assert_eq!(matcher.feed(" name=\"a"), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(
            matcher.feed(" xxxxxxxxxxxxxxxxxxxx name=\"b"),
            Verdict::Pending
        );
        assert_eq!(
            matcher.feed(&"c".repeat(23)),
            Verdict::NoMatch,
            "the sixty-fifth byte is past the cap"
        );
        assert_eq!(matcher.restart().as_deref(), Some(" name=\"a<call"));
        let found = matched(matcher.feed("\">"));
        assert_eq!((found.end(), found.span(Slot::Name)), (54, Some(28..52)));
    }

    #[test]
    fn a_header_started_again_holds_an_open_name_and_a_found_match_as_the_new_one_noted_them() {
        // A run of `x` may come before the name, so a new matcher behind the opener written again
        // opens its name at the first other character, where this one holds its name open from
        // before the opener: the two are compared at the third character, the name of each still
        // open. Started again, the name this one holds open began where the new one's did.
        let led = pattern([
            run(&Class::new([('x', 'x')], false), 0, None, true),
            captured(Slot::Name, &none_of(" >"), 1, None, true),
            Atom::Boundary,
        ]);
        let word = word();
        let mut matcher = after_opener(&led, &word, 10);
        assert_eq!(matcher.feed("ab"), Verdict::Pending);
        assert_eq!(matcher.feed_opener("call"), Verdict::Pending);
        assert_eq!(
            matcher.feed("xxbcd"),
            Verdict::NoMatch,
            "the eleventh byte is past the cap"
        );
        assert_eq!(matcher.restart().as_deref(), Some("abcall"));
        let found = matched(matcher.feed(" "));
        assert_eq!((found.end(), found.span(Slot::Name)), (5, Some(2..5)));

        // A match found between that place and the cap, with a thread before it that reads on,
        // is the new one's as well: its name began where the new one's did.
        let mut matcher = after_opener(&led, &word, 11);
        assert_eq!(matcher.feed("ab"), Verdict::Pending);
        assert_eq!(matcher.feed_opener("call"), Verdict::Pending);
        assert_eq!(
            matcher.feed("xxbc<<"),
            Verdict::NoMatch,
            "the twelfth byte is past the cap"
        );
        assert_eq!(matcher.restart().as_deref(), Some("abcall"));
        let found = matched(matcher.feed(" "));
        assert_eq!((found.end(), found.span(Slot::Name)), (4, Some(2..4)));
    }

    #[test]
    fn two_openers_fed_again_keep_both_places_and_none_follows_one_that_left_none() {
        // A header inside its name stands as a new one once that one is inside a name of its own
        // and a `>` there has ended every other reading of both. The opener comes twice before
        // that: both new matchers are read beside this one and both places are kept, in the
        // order of the text.
        let (word, named) = (word(), named());
        let mut matcher = after_opener(&named, &word, 27);
        assert_eq!(matcher.feed(" name=\"a"), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(
            matcher.feed(" name=\"b>c"),
            Verdict::NoMatch,
            "the twenty-eighth byte is past the cap"
        );
        assert_eq!(matcher.restart().as_deref(), Some(" name=\"a<call"));
        assert_eq!(matcher.held(), "<call name=\"b>c");
        assert_eq!(
            matcher.feed("defghijklmnop"),
            Verdict::NoMatch,
            "past the cap again"
        );
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        let found = matched(matcher.feed("\">"));
        assert_eq!((found.end(), found.span(Slot::Name)), (25, Some(7..23)));

        // A new matcher that dies leaves no place: a blank is no name. The bytes before a later
        // place would hold its opener, so none is noted behind it, though the new matcher behind
        // the next opener would come to stand as this one does.
        let name_led = pattern([
            captured(Slot::Name, &none_of(" >"), 1, None, true),
            run(&none_of(""), 0, None, false),
            lit(">"),
        ]);
        let mut matcher = after_opener(&name_led, &word, 15);
        assert_eq!(matcher.feed("n "), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.feed(" "), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(
            matcher.feed("m x"),
            Verdict::NoMatch,
            "the sixteenth byte is past the cap"
        );
        assert_eq!(matcher.restart(), None);
        assert_eq!(matcher.held(), "n <call <callm x");

        // One that never reads leaves none either: behind a word character no header begins.
        let mut matcher = after_opener(&named, &word, 27);
        assert_eq!(matcher.feed(" name=\"a"), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(matcher.feed("x"), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(
            matcher.feed(" name=\"b>"),
            Verdict::NoMatch,
            "the twenty-eighth byte is past the cap"
        );
        assert_eq!(matcher.restart(), None);
        assert_eq!(matcher.held(), " name=\"a<callx<call name=\"b>");
    }

    #[test]
    fn a_third_opener_beside_two_new_matchers_leaves_no_place_and_none_follows_it() {
        // Two new matchers are read beside this one when the opener comes a third time: no third
        // is started, and that opener leaves no place. The first two stand as this one once its
        // name has ended at a quote no `>` follows. The bytes before a place behind the fourth
        // opener would hold the third, so none is noted there, though a new matcher started
        // there would stand as this one at once.
        let (word, named) = (word(), named());
        let mut matcher = after_opener(&named, &word, 64);
        assert_eq!(matcher.feed(" name=\"a"), Verdict::Pending);
        for _ in 0..3 {
            assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        }
        assert_eq!(matcher.feed("\""), Verdict::Pending);
        assert_eq!(matcher.feed_opener(OPENER), Verdict::Pending);
        assert_eq!(
            matcher.feed(">c"),
            Verdict::NoMatch,
            "a `>` ends every reading"
        );
        assert_eq!(matcher.restart().as_deref(), Some(" name=\"a<call"));
        assert_eq!(matcher.feed(""), Verdict::NoMatch);
        assert_eq!(matcher.restart().as_deref(), Some(OPENER));
        assert_eq!(matcher.feed(""), Verdict::NoMatch);
        assert_eq!(matcher.restart(), None);
        assert_eq!(matcher.held(), "<call\"<call>c");
    }

    #[test]
    fn an_opener_inside_an_optional_literal_starts_again_with_the_name_of_the_new_one() {
        // The optional literal holds the opener, so the first new matcher takes it and its name
        // starts behind it, while the second starts inside the literal and its name starts at
        // once. Both stand as this one, whose name started long before: the first by what it had
        // noted, kept with its place, the second as this one stands now. Started again at the
        // first place this one holds what the first had noted, so the second keeps its own as
        // well: its name starts where it started, not behind the literal.
        let word = word();
        let name_behind = |literal: &str, least: u16| {
            pattern([
                Atom::Maybe(literal.into()),
                captured(Slot::Name, &none_of(" >"), least, None, true),
                Atom::Boundary,
            ])
        };
        // An opener of one character, every one of them fed as an opener: three, the last two the
        // end of the literal; then two, the second the start of the literal, before a name of
        // one character at least.
        for (literal, least, opener, cap, led, rest, before) in [
            ("XOO", 0, 'O', 10, "abcOXOO", "abcdefgh", ["abcO", "XO"]),
            ("jj", 1, 'j', 7, "abjj", "jnmwxyz", ["abj", "j"]),
        ] {
            let header = name_behind(literal, least);
            let mut matcher = Matcher::new(&header, &[], &word, Some(opener)).hold_cap(Some(cap));
            for next in led.chars() {
                let piece = next.to_string();
                let said = if next == opener {
                    matcher.feed_opener(&piece)
                } else {
                    matcher.feed(&piece)
                };
                assert_eq!(said, Verdict::Pending, "{literal}: {led}");
            }
            assert_eq!(
                matcher.feed(rest),
                Verdict::NoMatch,
                "{literal}: past the cap"
            );
            let [first, second] = before;
            assert_eq!(matcher.restart().as_deref(), Some(first), "{literal}");
            assert_eq!(matcher.feed(""), Verdict::NoMatch, "{literal}: again");
            assert_eq!(matcher.restart().as_deref(), Some(second), "{literal}");
            let name = matcher.held().len();
            let found = matched(matcher.feed(" "));
            assert_eq!(
                (found.end(), found.span(Slot::Name)),
                (name, Some(0..name)),
                "{literal}: the name is all that is held"
            );
        }
    }
}
