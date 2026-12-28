//! The cased-letter template, the pre-tokenizer of the families whose letter runs are cut by case,
//! matched by a scanner.

use super::{
    block,
    pattern::{
        clitic_match, concat, each_match, each_match_by_blocks, plain_class, previous_boundary,
        repeat, Class, Node,
    },
    scan::{Bits, Roles, WordScan},
};

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub(super) enum Role {
    Lead1,
    Upper1,
    Lower1,
    Lead2,
    Upper2,
    Lower2,
    Digit,
    PunctPrefix,
    Punct,
    PunctBreak,
    BreakSpace,
    Break,
    TrailSpace,
    NotTrail,
    Space,
    /// The run a template opens with (`[\p{Han}]+`): the last role, which a
    /// template without the run has no class for.
    Run,
}

const ROLES: [Role; 16] = [
    Role::Lead1,
    Role::Upper1,
    Role::Lower1,
    Role::Lead2,
    Role::Upper2,
    Role::Lower2,
    Role::Digit,
    Role::PunctPrefix,
    Role::Punct,
    Role::PunctBreak,
    Role::BreakSpace,
    Role::Break,
    Role::TrailSpace,
    Role::NotTrail,
    Role::Space,
    Role::Run,
];

impl Role {
    #[inline(always)]
    pub(super) const fn bit(self) -> Bits {
        1 << (self as u32)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Scanner {
    roles: Roles,
    clitics1: Vec<Vec<usize>>,
    clitics2: Vec<Vec<usize>>,
    clitic_start: [bool; 128],
    clitic_beyond_ascii: bool,
    digit_cap: u32,
    blocks: bool,
    take_slash: bool,
}

fn letters(
    node: &Node,
    upper_min: u32,
    lower_min: u32,
) -> Option<(usize, usize, usize, Vec<Vec<usize>>)> {
    let (core, clitics) = match concat(node)? {
        [lead, upper, lower] => ([lead, upper, lower], Vec::new()),
        [lead, upper, lower, clitics] => ([lead, upper, lower], clitic_group(clitics)?),
        _ => return None,
    };
    Some((
        repeat(core[0], 0, 1)?,
        repeat(core[1], upper_min, u32::MAX)?,
        repeat(core[2], lower_min, u32::MAX)?,
        clitics,
    ))
}

fn clitic_group(node: &Node) -> Option<Vec<Vec<usize>>> {
    let Node::Repeat {
        node,
        min: 0,
        max: 1,
        ..
    } = node
    else {
        return None;
    };
    let Node::Alt { alternatives, .. } = &**node else {
        return None;
    };
    let clitics = alternatives
        .iter()
        .map(|alternative| match alternative {
            Node::Class(class) => Some(vec![*class]),
            Node::Concat(nodes) => nodes.iter().map(plain_class).collect(),
            _ => None,
        })
        .collect::<Option<Vec<Vec<usize>>>>()?;
    (!clitics.is_empty() && clitics.iter().all(|alternative| !alternative.is_empty()))
        .then_some(clitics)
}

impl Scanner {
    /// A template opening with a run is the scanner's only when no character of the run's class can
    /// begin a letter body; the role table holds no lead-in bit for it.
    pub(super) fn recognize(root: &Node, classes: &[Class]) -> Option<Self> {
        let Node::Alt { alternatives, .. } = root else {
            return None;
        };
        let (run, alternatives) = match alternatives.as_slice() {
            [run, seven @ ..] if seven.len() == 7 => (Some(repeat(run, 1, u32::MAX)?), seven),
            alternatives => (None, alternatives),
        };
        let [first, second, digits, punct, breaks, trail, space] = alternatives else {
            return None;
        };
        let (lead1, upper1, lower1, clitics1) = letters(first, 0, 1)?;
        let (lead2, upper2, lower2, clitics2) = letters(second, 1, 0)?;
        if clitics1.is_empty() != clitics2.is_empty() {
            return None;
        }
        let (digit, digit_cap) = match digits {
            Node::Class(class) => (*class, 1),
            Node::ClassRepeat {
                class,
                min: 1,
                max,
                possessive: false,
            } => (*class, *max),
            _ => return None,
        };
        let [punct_prefix, punct_run, punct_break] = concat(punct)? else {
            return None;
        };
        let [break_space, break_run] = concat(breaks)? else {
            return None;
        };
        let [trail_space, not_trail] = concat(trail)? else {
            return None;
        };
        let Node::NotAhead(not_trail) = not_trail else {
            return None;
        };
        let of = |role: Role| -> Option<usize> {
            Some(match role {
                Role::Lead1 => lead1,
                Role::Upper1 => upper1,
                Role::Lower1 => lower1,
                Role::Lead2 => lead2,
                Role::Upper2 => upper2,
                Role::Lower2 => lower2,
                Role::Digit => digit,
                Role::PunctPrefix => repeat(punct_prefix, 0, 1)?,
                Role::Punct => repeat(punct_run, 1, u32::MAX)?,
                Role::PunctBreak => repeat(punct_break, 0, u32::MAX)?,
                Role::BreakSpace => repeat(break_space, 0, u32::MAX)?,
                Role::Break => repeat(break_run, 1, u32::MAX)?,
                Role::TrailSpace => repeat(trail_space, 1, u32::MAX)?,
                Role::NotTrail => *not_trail,
                Role::Space => repeat(space, 1, u32::MAX)?,
                Role::Run => run?,
            })
        };
        // The run's role is the last: a template without the run has the
        // tables it had, and no character holds the role's bit.
        let role_classes = ROLES[..ROLES.len() - usize::from(run.is_none())]
            .iter()
            .map(|&role| of(role).map(|class| &classes[class]))
            .collect::<Option<Vec<&Class>>>()?;
        let mut roles = Roles::build(&role_classes);
        if run.is_some() {
            let bodies = Role::Upper1.bit() | Role::Lower1.bit() | Role::Upper2.bit();
            if roles.some_char_holds_both(Role::Run.bit(), bodies) {
                return None;
            }
            roles.clear_where(Role::Run.bit(), Role::Lead1.bit() | Role::Lead2.bit());
        }
        let mut clitic_start = [false; 128];
        let mut clitic_beyond_ascii = false;
        for alternative in clitics1.iter().chain(&clitics2) {
            let class = &classes[alternative[0]];
            for (code, start) in clitic_start.iter_mut().enumerate() {
                *start |= class.contains(char::from(code as u8));
            }
            clitic_beyond_ascii |= class.may_hold_beyond_ascii();
        }
        let mut scanner = Self {
            roles,
            clitics1,
            clitics2,
            clitic_start,
            clitic_beyond_ascii,
            digit_cap,
            blocks: false,
            take_slash: false,
        };
        scanner.take_slash = (scanner.roles.ascii_members(Role::PunctBreak.bit()) >> b'/') & 1 != 0;
        scanner.blocks = scanner.tiles() && scanner.reads_ascii_as_blocks(classes);
        Some(scanner)
    }

    pub(super) fn blocks(&self) -> bool {
        self.blocks
    }

    /// Every character must hold a role that starts a piece: the encoder's block routine keeps no
    /// cursor to find a gap by.
    fn tiles(&self) -> bool {
        self.roles.every_char_holds(
            Role::Lower1.bit()
                | Role::Upper2.bit()
                | Role::Digit.bit()
                | Role::Punct.bit()
                | Role::Space.bit()
                | Role::Run.bit(),
        )
    }

    /// The pass computes the starts from the plain ASCII sets, so every role must hold exactly its
    /// set of them (the opening run none).
    fn reads_ascii_as_blocks(&self, classes: &[Class]) -> bool {
        let ascii = |test: &dyn Fn(u8) -> bool| {
            (0..128u8)
                .filter(|&code| test(code))
                .fold(0u128, |set, code| set | (1 << code))
        };
        let capitals = ascii(&|code| code.is_ascii_uppercase());
        let smalls = ascii(&|code| code.is_ascii_lowercase());
        let letters = capitals | smalls;
        let digits = ascii(&block::is_digit);
        let spaces = ascii(&block::is_space);
        let breaks = ascii(&block::is_break);
        let lead = !(letters | digits | breaks);
        let roles = [
            (Role::Lead1, lead),
            (Role::Upper1, capitals),
            (Role::Lower1, smalls),
            (Role::Lead2, lead),
            (Role::Upper2, capitals),
            (Role::Lower2, smalls),
            (Role::Digit, digits),
            (Role::PunctPrefix, 1 << b' '),
            (Role::Punct, !(letters | digits | spaces)),
            (
                Role::PunctBreak,
                breaks | (u128::from(self.take_slash) << b'/'),
            ),
            (Role::BreakSpace, spaces),
            (Role::Break, breaks),
            (Role::TrailSpace, spaces),
            (Role::NotTrail, !spaces),
            (Role::Space, spaces),
            (Role::Run, 0),
        ];
        let clitics_go_on_in_letters = self.clitics1.iter().all(|clitic| {
            (2..=block::BLOCK).contains(&clitic.len())
                && clitic[1..].iter().all(|&class| {
                    ascii(&|code| classes[class].contains(char::from(code))) & !letters == 0
                })
        });
        let members = |class: usize| ascii(&|code| classes[class].contains(char::from(code)));
        let same_clitics = self.clitics1.len() == self.clitics2.len()
            && self
                .clitics1
                .iter()
                .zip(&self.clitics2)
                .all(|(one, other)| {
                    one.len() == other.len()
                        && one
                            .iter()
                            .zip(other)
                            .all(|(&a, &b)| members(a) == members(b))
                });
        let quote = !self.clitics1.is_empty();
        roles
            .into_iter()
            .all(|(role, set)| self.roles.ascii_members(role.bit()) == set)
            && same_clitics
            && (0..128).all(|code| self.clitic_start[code] == (quote && code == usize::from(b'\'')))
            && clitics_go_on_in_letters
            && (self.digit_cap < u64::BITS || self.digit_cap == u32::MAX)
    }

    #[inline(always)]
    pub(super) fn block_pass<F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        from: usize,
        f: &mut F,
    ) -> usize {
        block::cased_pieces(
            text.as_bytes(),
            from,
            self.digit_cap,
            self.take_slash,
            |at| clitic_match(classes, text, at, &self.clitics1),
            f,
        )
    }

    #[inline(always)]
    pub(super) fn for_each_match_by_blocks<const WORDS: bool, F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        f: &mut F,
    ) {
        each_match_by_blocks(
            text,
            #[inline(always)]
            |from, f| self.block_pass(classes, text, from, f),
            #[inline(always)]
            |pos| self.match_at::<WORDS>(classes, text, pos),
            f,
        );
    }

    #[cfg(test)]
    pub(super) fn digit_cap(&self) -> u32 {
        self.digit_cap
    }

    #[cfg(test)]
    pub(super) fn roles(&self) -> &Roles {
        &self.roles
    }

    #[cfg(test)]
    pub(super) fn clitics(&self) -> usize {
        self.clitics1.len()
    }

    #[inline(always)]
    fn clitic_end(
        &self,
        classes: &[Class],
        text: &str,
        end: usize,
        clitics: &[Vec<usize>],
    ) -> usize {
        if clitics.is_empty() {
            return end;
        }
        let Some(&byte) = text.as_bytes().get(end) else {
            return end;
        };
        let may_start = if byte < 0x80 {
            self.clitic_start[usize::from(byte)]
        } else {
            self.clitic_beyond_ascii
        };
        if may_start {
            clitic_match(classes, text, end, clitics).unwrap_or(end)
        } else {
            end
        }
    }

    /// When no lower character follows the upper run, that run gives back to its last character
    /// that is also of the lower class (the classes share Lm, Lo and M).
    #[inline(always)]
    fn lower_body<const WORDS: bool>(
        &self,
        classes: &[Class],
        text: &str,
        q: usize,
        upper: Role,
        lower: Role,
        clitics: &[Vec<usize>],
    ) -> Option<usize> {
        let (p, last_lower_end) = self.roles.run_end_marked(text, q, upper.bit(), lower.bit());
        if let Some((bits, len)) = self.roles.at(text, p) {
            if bits & lower.bit() != 0 {
                let end =
                    self.roles
                        .run_end_as::<{ WordScan::LOWER }, WORDS>(text, p + len, lower.bit());
                return Some(self.clitic_end(classes, text, end, clitics));
            }
        }
        last_lower_end.map(|end| self.clitic_end(classes, text, end, clitics))
    }

    /// Nothing after the upper run can fail, so it never gives back.
    #[inline(always)]
    fn upper_body<const WORDS: bool>(
        &self,
        classes: &[Class],
        text: &str,
        q: usize,
        upper: Role,
        lower: Role,
        clitics: &[Vec<usize>],
    ) -> Option<usize> {
        let (bits, len) = self.roles.at(text, q)?;
        if bits & upper.bit() == 0 {
            return None;
        }
        let end = self
            .roles
            .run_end_as::<{ WordScan::UPPER }, WORDS>(text, q + len, upper.bit());
        let end = self
            .roles
            .run_end_as::<{ WordScan::LOWER }, WORDS>(text, end, lower.bit());
        Some(self.clitic_end(classes, text, end, clitics))
    }

    /// Compiled into its callers' loops: out of line it was a call per piece, and every value the
    /// loop keeps across a call is a spill.
    #[inline(always)]
    pub(super) fn match_at<const WORDS: bool>(
        &self,
        classes: &[Class],
        text: &str,
        pos: usize,
    ) -> Option<usize> {
        let (c, len) = self.roles.at(text, pos)?;
        let after = pos + len;
        // A combining mark is a lead-in and a letter-run character at once, so the body is tried at
        // the character itself as well.
        if c & Role::Lead1.bit() != 0 {
            if let Some(end) = self.lower_body::<WORDS>(
                classes,
                text,
                after,
                Role::Upper1,
                Role::Lower1,
                &self.clitics1,
            ) {
                return Some(end);
            }
        }
        if c & (Role::Upper1.bit() | Role::Lower1.bit()) != 0 {
            if let Some(end) = self.lower_body::<WORDS>(
                classes,
                text,
                pos,
                Role::Upper1,
                Role::Lower1,
                &self.clitics1,
            ) {
                return Some(end);
            }
        }
        if c & Role::Lead2.bit() != 0 {
            if let Some(end) = self.upper_body::<WORDS>(
                classes,
                text,
                after,
                Role::Upper2,
                Role::Lower2,
                &self.clitics2,
            ) {
                return Some(end);
            }
        }
        if c & Role::Upper2.bit() != 0 {
            return self.upper_body::<WORDS>(
                classes,
                text,
                pos,
                Role::Upper2,
                Role::Lower2,
                &self.clitics2,
            );
        }
        // No letter alternative takes a character of the opening run, so the first alternative is
        // read here and other pieces pay no test for it.
        if c & (Role::Digit.bit() | Role::Run.bit()) != 0 {
            if c & Role::Run.bit() != 0 {
                return Some(self.roles.run_end(text, after, Role::Run.bit()));
            }
            let mut end = after;
            let mut count = 1;
            while count < self.digit_cap {
                match self.roles.at(text, end) {
                    Some((d, n)) if d & Role::Digit.bit() != 0 => {
                        end += n;
                        count += 1;
                    }
                    _ => break,
                }
            }
            return Some(end);
        }
        if c & Role::PunctPrefix.bit() != 0 {
            if let Some((d, n)) = self.roles.at(text, after) {
                if d & Role::Punct.bit() != 0 {
                    let end = self.roles.run_end(text, after + n, Role::Punct.bit());
                    return Some(self.roles.run_end(text, end, Role::PunctBreak.bit()));
                }
            }
        }
        if c & Role::Punct.bit() != 0 {
            let end = self.roles.run_end(text, after, Role::Punct.bit());
            return Some(self.roles.run_end(text, end, Role::PunctBreak.bit()));
        }
        // The greedy whitespace run gives back to the last position where a line break stands,
        // inside the run or right after it.
        let mut end = pos;
        let mut last_break = None;
        loop {
            match self.roles.at(text, end) {
                Some((d, n)) if d & Role::BreakSpace.bit() != 0 => {
                    if d & Role::Break.bit() != 0 {
                        last_break = Some(end);
                    }
                    end += n;
                }
                Some((d, _)) if d & Role::Break.bit() != 0 => {
                    last_break = Some(end);
                    break;
                }
                _ => break,
            }
        }
        if let Some(start) = last_break {
            return Some(self.roles.run_end(text, start, Role::Break.bit()));
        }
        // The greedy run gives back its last character while a non-space follows it, down to one.
        if c & Role::TrailSpace.bit() != 0 {
            let mut end = self.roles.run_end_as::<{ WordScan::SPACES }, WORDS>(
                text,
                after,
                Role::TrailSpace.bit(),
            );
            loop {
                match self.roles.at(text, end) {
                    Some((d, _)) if d & Role::NotTrail.bit() != 0 => {}
                    _ => return Some(end),
                }
                let shorter = previous_boundary(text, end);
                if shorter == pos {
                    break;
                }
                end = shorter;
            }
        }
        if c & Role::Space.bit() != 0 {
            return Some(self.roles.run_end_as::<{ WordScan::SPACES }, WORDS>(
                text,
                after,
                Role::Space.bit(),
            ));
        }
        None
    }

    #[inline(always)]
    pub(super) fn for_each_match<const WORDS: bool, F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        f: &mut F,
    ) {
        #[cfg(test)]
        super::CASED_GENERAL_UNITS.with(|n| n.set(n.get() + 1));
        // The closure stays inside the encoder's loop; out of line, the call per piece would be
        // back.
        each_match(
            text,
            #[inline(always)]
            |pos| self.match_at::<WORDS>(classes, text, pos),
            f,
        );
    }

    #[inline(always)]
    fn ascii_lower(
        &self,
        classes: &[Class],
        text: &str,
        q: usize,
        upper: Role,
        lower: Role,
        clitics: &[Vec<usize>],
    ) -> Option<usize> {
        let (p, last_lower_end) =
            self.roles
                .run_end_marked_ascii(text, q, upper.bit(), lower.bit());
        if self
            .roles
            .at_by::<true>(text, p)
            .is_some_and(|(bits, _)| bits & lower.bit() != 0)
        {
            let end = self
                .roles
                .run_end_ascii::<{ WordScan::LOWER }>(text, p + 1, lower.bit());
            return Some(self.clitic_end(classes, text, end, clitics));
        }
        last_lower_end.map(|end| self.clitic_end(classes, text, end, clitics))
    }

    #[inline(always)]
    fn ascii_upper(
        &self,
        classes: &[Class],
        text: &str,
        q: usize,
        upper: Role,
        lower: Role,
        clitics: &[Vec<usize>],
    ) -> Option<usize> {
        if !self
            .roles
            .at_by::<true>(text, q)
            .is_some_and(|(bits, _)| bits & upper.bit() != 0)
        {
            return None;
        }
        let end = self
            .roles
            .run_end_ascii::<{ WordScan::UPPER }>(text, q + 1, upper.bit());
        let end = self
            .roles
            .run_end_ascii::<{ WordScan::LOWER }>(text, end, lower.bit());
        Some(self.clitic_end(classes, text, end, clitics))
    }

    #[inline(always)]
    fn match_at_ascii(&self, classes: &[Class], text: &str, pos: usize) -> Option<usize> {
        let roles = &self.roles;
        let has = |p: usize, bit| {
            roles
                .at_by::<true>(text, p)
                .is_some_and(|(d, _)| d & bit != 0)
        };
        let (c, _) = roles.at_by::<true>(text, pos)?;
        let after = pos + 1;
        // A custom pattern can give an ASCII byte both a lead and a letter role (shipped cased
        // patterns keep the two ASCII sets disjoint), so the body is tried at pos as well.
        if c & Role::Lead1.bit() != 0 {
            if let Some(end) = self.ascii_lower(
                classes,
                text,
                after,
                Role::Upper1,
                Role::Lower1,
                &self.clitics1,
            ) {
                return Some(end);
            }
        }
        if c & (Role::Upper1.bit() | Role::Lower1.bit()) != 0 {
            if let Some(end) = self.ascii_lower(
                classes,
                text,
                pos,
                Role::Upper1,
                Role::Lower1,
                &self.clitics1,
            ) {
                return Some(end);
            }
        }
        if c & Role::Lead2.bit() != 0 {
            if let Some(end) = self.ascii_upper(
                classes,
                text,
                after,
                Role::Upper2,
                Role::Lower2,
                &self.clitics2,
            ) {
                return Some(end);
            }
        }
        if c & Role::Upper2.bit() != 0 {
            return self.ascii_upper(
                classes,
                text,
                pos,
                Role::Upper2,
                Role::Lower2,
                &self.clitics2,
            );
        }
        if c & (Role::Digit.bit() | Role::Run.bit()) != 0 {
            if c & Role::Run.bit() != 0 {
                return Some(roles.run_end_of::<true>(text, after, Role::Run.bit()));
            }
            let (mut end, mut count) = (after, 1);
            while count < self.digit_cap && has(end, Role::Digit.bit()) {
                end += 1;
                count += 1;
            }
            return Some(end);
        }
        if c & Role::PunctPrefix.bit() != 0 && has(after, Role::Punct.bit()) {
            let end = roles.run_end_of::<true>(text, after + 1, Role::Punct.bit());
            return Some(roles.run_end_of::<true>(text, end, Role::PunctBreak.bit()));
        }
        if c & Role::Punct.bit() != 0 {
            let end = roles.run_end_of::<true>(text, after, Role::Punct.bit());
            return Some(roles.run_end_of::<true>(text, end, Role::PunctBreak.bit()));
        }
        // The greedy whitespace run gives back to the last position where a line break stands,
        // inside the run or right after it.
        let (mut end, mut last_break) = (pos, None);
        while let Some((d, _)) = roles.at_by::<true>(text, end) {
            if d & Role::Break.bit() != 0 {
                last_break = Some(end);
            }
            if d & Role::BreakSpace.bit() == 0 {
                break;
            }
            end += 1;
        }
        if let Some(start) = last_break {
            return Some(roles.run_end_of::<true>(text, start, Role::Break.bit()));
        }
        // The greedy run gives back its last character while a non-space follows it, down to one.
        if c & Role::TrailSpace.bit() != 0 {
            let mut end =
                roles.run_end_ascii::<{ WordScan::SPACES }>(text, after, Role::TrailSpace.bit());
            while has(end, Role::NotTrail.bit()) {
                end -= 1;
                if end == pos {
                    break;
                }
            }
            if end > pos {
                return Some(end);
            }
        }
        if c & Role::Space.bit() != 0 {
            return Some(roles.run_end_ascii::<{ WordScan::SPACES }>(
                text,
                after,
                Role::Space.bit(),
            ));
        }
        None
    }

    #[inline(always)]
    pub(super) fn for_each_ascii_match<F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        f: &mut F,
    ) {
        let mut pos = 0;
        while pos < text.len() {
            match self.match_at_ascii(classes, text, pos) {
                Some(end) if end > pos => {
                    f(pos, end);
                    pos = end;
                }
                _ => pos += 1,
            }
        }
    }
}
