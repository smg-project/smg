//! The `ByteLevel` pre-tokenizer's own split pattern, matched by a scanner that gives the
//! backtracking program's pieces.

use super::{
    pattern::{clitic_match, concat, plain_class, previous_boundary, repeat, Class, Node},
    scan::{Bits, Roles},
};

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
enum Role {
    Clitic,
    LetterPrefix,
    Letter,
    DigitPrefix,
    Digit,
    PunctPrefix,
    Punct,
    TrailSpace,
    NotTrail,
    Space,
}

const ROLES: [Role; 10] = [
    Role::Clitic,
    Role::LetterPrefix,
    Role::Letter,
    Role::DigitPrefix,
    Role::Digit,
    Role::PunctPrefix,
    Role::Punct,
    Role::TrailSpace,
    Role::NotTrail,
    Role::Space,
];

impl Role {
    #[inline(always)]
    const fn bit(self) -> Bits {
        1 << (self as u32)
    }
}

#[derive(Debug, Clone)]
pub(super) struct Scanner {
    roles: Roles,
    clitics: Vec<Vec<usize>>,
}

fn led_run(node: &Node) -> Option<(usize, usize)> {
    let [lead, run] = concat(node)? else {
        return None;
    };
    Some((repeat(lead, 0, 1)?, repeat(run, 1, u32::MAX)?))
}

impl Scanner {
    pub(super) fn recognize(root: &Node, classes: &[Class]) -> Option<Self> {
        let Node::Alt { alternatives, .. } = root else {
            return None;
        };
        let (clitics, [letters, digits, punct, trail, space]) = alternatives.split_last_chunk()?;
        let clitics = clitics
            .iter()
            .map(|alternative| match alternative {
                Node::Class(class) => Some(vec![*class]),
                Node::Concat(nodes) => nodes.iter().map(plain_class).collect(),
                _ => None,
            })
            .collect::<Option<Vec<Vec<usize>>>>()?;
        // One role says where a clitic may begin: all clitics must begin with the first one's
        // class.
        let opening = *clitics.first()?.first()?;
        let open_alike = clitics.iter().all(|clitic| {
            clitic
                .first()
                .is_some_and(|&class| classes[class].same_set(&classes[opening]))
        });
        if !open_alike {
            return None;
        }
        let (letter_prefix, letter) = led_run(letters)?;
        let (digit_prefix, digit) = led_run(digits)?;
        let (punct_prefix, punct) = led_run(punct)?;
        let [trail_space, Node::NotAhead(not_trail)] = concat(trail)? else {
            return None;
        };
        let trail_space = repeat(trail_space, 1, u32::MAX)?;
        let space = repeat(space, 1, u32::MAX)?;
        let role_classes = ROLES.map(|role| {
            &classes[match role {
                Role::Clitic => opening,
                Role::LetterPrefix => letter_prefix,
                Role::Letter => letter,
                Role::DigitPrefix => digit_prefix,
                Role::Digit => digit,
                Role::PunctPrefix => punct_prefix,
                Role::Punct => punct,
                Role::TrailSpace => trail_space,
                Role::NotTrail => *not_trail,
                Role::Space => space,
            }]
        });
        Some(Self {
            roles: Roles::build(&role_classes),
            clitics,
        })
    }

    #[cfg(test)]
    pub(super) fn clitics(&self) -> usize {
        self.clitics.len()
    }

    #[inline(always)]
    fn led_run_end(
        &self,
        text: &str,
        c: Bits,
        after: usize,
        lead: Role,
        run: Role,
    ) -> Option<usize> {
        if c & lead.bit() != 0 {
            if let Some((d, n)) = self.roles.at(text, after) {
                if d & run.bit() != 0 {
                    return Some(self.roles.run_end(text, after + n, run.bit()));
                }
            }
        }
        (c & run.bit() != 0).then(|| self.roles.run_end(text, after, run.bit()))
    }

    #[inline(always)]
    pub(super) fn match_at(&self, classes: &[Class], text: &str, pos: usize) -> Option<usize> {
        let (c, len) = self.roles.at(text, pos)?;
        let after = pos + len;
        if c & Role::Clitic.bit() != 0 {
            if let Some(end) = clitic_match(classes, text, pos, &self.clitics) {
                return Some(end);
            }
        }
        for (lead, run) in [
            (Role::LetterPrefix, Role::Letter),
            (Role::DigitPrefix, Role::Digit),
            (Role::PunctPrefix, Role::Punct),
        ] {
            if let Some(end) = self.led_run_end(text, c, after, lead, run) {
                return Some(end);
            }
        }
        // The greedy run gives back its last character while a non-space follows it, down to one.
        if c & Role::TrailSpace.bit() != 0 {
            let mut end = self.roles.run_end(text, after, Role::TrailSpace.bit());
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
            return Some(self.roles.run_end(text, after, Role::Space.bit()));
        }
        None
    }

    #[inline(always)]
    pub(super) fn matches<'s, 't>(
        &'s self,
        classes: &'s [Class],
        text: &'t str,
    ) -> Matches<'s, 't> {
        Matches {
            scanner: self,
            classes,
            text,
            pos: 0,
        }
    }
}

pub(super) struct Matches<'s, 't> {
    scanner: &'s Scanner,
    classes: &'s [Class],
    text: &'t str,
    pos: usize,
}

impl Iterator for Matches<'_, '_> {
    type Item = (usize, usize);

    #[inline(always)]
    fn next(&mut self) -> Option<(usize, usize)> {
        while self.pos < self.text.len() {
            let start = self.pos;
            if let Some(end) = self.scanner.match_at(self.classes, self.text, start) {
                debug_assert!(end > start, "no alternative matches empty");
                self.pos = end;
                return Some((start, end));
            }
            // No alternative starts with this character (the split's own classes hold every
            // character; other classes may not): the search passes over it, as the program's does.
            self.pos += self.text[start..].chars().next().map_or(1, char::len_utf8);
        }
        None
    }
}
