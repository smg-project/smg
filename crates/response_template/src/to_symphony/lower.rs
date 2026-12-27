//! Lowering a pattern into the linear pieces a symphony table holds; a refused construct is named
//! and the walk goes on, so one pass names every unreadable construct.

use std::sync::OnceLock;

use symphony::shape::{Atom, Class, Pattern, Slot};

use super::refusal::{Construct, Refused};
use crate::{
    py,
    pyre::{self, Escape, Look, Node, Other, Quantifier, Regex, Set},
};

pub(super) const MAX_ALTERNATIVES: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Chars {
    ranges: Vec<(char, char)>,
    negated: bool,
}

impl Chars {
    pub(super) fn new(mut ranges: Vec<(char, char)>, negated: bool) -> Self {
        ranges.retain(|(lo, hi)| lo <= hi);
        ranges.sort_unstable();
        let mut merged: Vec<(char, char)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            match merged.last_mut() {
                Some((_, last)) if next(*last).is_none_or(|after| lo <= after) => {
                    *last = (*last).max(hi);
                }
                _ => merged.push((lo, hi)),
            }
        }
        Self {
            ranges: merged,
            negated,
        }
    }

    fn complement(ranges: &[(char, char)]) -> Vec<(char, char)> {
        let mut out = Vec::new();
        let mut from = Some('\0');
        for &(lo, hi) in ranges {
            if let Some(start) = from {
                if let Some(end) = previous(lo).filter(|&end| start <= end) {
                    out.push((start, end));
                }
            }
            from = next(hi);
        }
        if let Some(start) = from {
            out.push((start, char::MAX));
        }
        out
    }

    fn members(&self) -> Vec<(char, char)> {
        if self.negated {
            Self::complement(&self.ranges)
        } else {
            self.ranges.clone()
        }
    }

    pub(super) fn all(&self, test: impl Fn(char) -> bool) -> bool {
        let members = self.members();
        !members.is_empty() && members.iter().all(|&(lo, hi)| (lo..=hi).all(&test))
    }

    pub(super) fn contains(&self, c: char) -> bool {
        let at = self.ranges.partition_point(|&(lo, _)| lo <= c);
        let inside = at > 0 && c <= self.ranges[at - 1].1;
        inside != self.negated
    }

    pub(super) fn class(&self) -> Class {
        Class::new(self.ranges.iter().copied(), self.negated)
    }

    fn describe(&self) -> String {
        let members = self.members();
        if members == [('\0', char::MAX)] {
            return ".".to_owned();
        }
        let [word, space, digit] = tables();
        for (table, plain, negated) in [
            (word, "\\w", "\\W"),
            (space, "\\s", "\\S"),
            (digit, "\\d", "\\D"),
        ] {
            if members == *table {
                return plain.to_owned();
            }
            if members == Self::complement(table) {
                return negated.to_owned();
            }
        }
        let hat = if self.negated { "^" } else { "" };
        if self.ranges.len() > 8 {
            return format!("[{hat}{} ranges]", self.ranges.len());
        }
        let one = |c: char| match c {
            '\\' | ']' | '^' | '-' => format!("\\{c}"),
            c if c.is_ascii_graphic() || c == ' ' => c.to_string(),
            c => c.escape_default().to_string(),
        };
        let ranges: String = self
            .ranges
            .iter()
            .map(|&(lo, hi)| {
                if lo == hi {
                    one(lo)
                } else {
                    format!("{}-{}", one(lo), one(hi))
                }
            })
            .collect();
        format!("[{hat}{ranges}]")
    }
}

/// The character after `c`, skipping the surrogates no text holds.
fn next(c: char) -> Option<char> {
    match c {
        '\u{D7FF}' => Some('\u{E000}'),
        c => char::from_u32(u32::from(c) + 1),
    }
}

fn previous(c: char) -> Option<char> {
    match c {
        '\u{E000}' => Some('\u{D7FF}'),
        c => u32::from(c).checked_sub(1).and_then(char::from_u32),
    }
}

fn table(test: fn(char) -> bool) -> Vec<(char, char)> {
    let mut out: Vec<(char, char)> = Vec::new();
    for c in (0..=u32::from(char::MAX)).filter_map(char::from_u32) {
        if !test(c) {
            continue;
        }
        match out.last_mut() {
            Some((_, hi)) if next(*hi) == Some(c) => *hi = c,
            _ => out.push((c, c)),
        }
    }
    out
}

/// The `regex` module's `\w`, `\s` and `\d`, as ranges, computed once.
fn tables() -> &'static [Vec<(char, char)>; 3] {
    static TABLES: OnceLock<[Vec<(char, char)>; 3]> = OnceLock::new();
    TABLES.get_or_init(|| {
        [
            table(pyre::is_word),
            table(char::is_whitespace),
            table(pyre::is_digit),
        ]
    })
}

pub(super) fn word() -> Class {
    Chars::new(escape_ranges(Escape::Word), false).class()
}

fn escape_ranges(escape: Escape) -> Vec<(char, char)> {
    let [word, space, digit] = tables();
    match escape {
        Escape::Word => word.clone(),
        Escape::NotWord => Chars::complement(word),
        Escape::Space => space.clone(),
        Escape::NotSpace => Chars::complement(space),
        Escape::Digit => digit.clone(),
        Escape::NotDigit => Chars::complement(digit),
    }
}

pub(super) fn chars(set: &Set) -> Result<Chars, Refused> {
    match set {
        Set::Char(c) => Ok(Chars::new(vec![(*c, *c)], false)),
        Set::Any => Ok(Chars::new(Vec::new(), true)),
        Set::Escape(escape) => Ok(Chars::new(escape_ranges(*escape), false)),
        Set::Property(name) => Err(Refused::new(
            Construct::Property,
            format!("the property or POSIX class {name}"),
        )),
        Set::Class {
            negated,
            ranges,
            escapes,
            properties,
        } => {
            if let Some(name) = properties.first() {
                return Err(Refused::new(
                    Construct::Property,
                    format!("the property or POSIX class {name} in a class"),
                ));
            }
            let mut all = ranges.to_vec();
            for escape in escapes {
                all.extend(escape_ranges(*escape));
            }
            Ok(Chars::new(all, *negated))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Item {
    Lit(String),
    Run {
        chars: Chars,
        min: u16,
        max: Option<u16>,
        greedy: bool,
        capture: Option<Slot>,
    },
    Boundary,
    Maybe(String),
}

impl Item {
    pub(super) fn atom(&self) -> Atom {
        match self {
            Self::Lit(text) => Atom::Lit(text.as_str().into()),
            Self::Run {
                chars,
                min,
                max,
                greedy,
                capture,
            } => Atom::Run {
                class: chars.class(),
                min: *min,
                max: *max,
                greedy: *greedy,
                capture: *capture,
            },
            Self::Boundary => Atom::Boundary,
            Self::Maybe(text) => Atom::Maybe(text.as_str().into()),
        }
    }

    /// Whether this is optional whitespace, which is what Python's `str.strip` removes, so trimming
    /// the state beside the marker drops the same text the pattern takes.
    pub(super) fn is_slack(&self) -> bool {
        match self {
            Self::Run {
                chars,
                min: 0,
                greedy: true,
                capture: None,
                ..
            } => chars.all(py::is_space),
            Self::Maybe(text) => text.chars().all(py::is_space),
            _ => false,
        }
    }

    pub(super) fn describe(&self) -> String {
        match self {
            Self::Lit(text) => format!("{text:?}"),
            Self::Maybe(text) => format!("({text:?})?"),
            Self::Boundary => "\\b".to_owned(),
            Self::Run {
                chars,
                min,
                max,
                greedy,
                capture,
            } => {
                let repeat = match (min, max) {
                    (0, None) => "*".to_owned(),
                    (1, None) => "+".to_owned(),
                    (0, Some(1)) => "?".to_owned(),
                    (min, None) => format!("{{{min},}}"),
                    (min, Some(max)) if min == max => format!("{{{min}}}"),
                    (min, Some(max)) => format!("{{{min},{max}}}"),
                };
                let lazy = if *greedy { "" } else { "?" };
                let run = format!("{}{repeat}{lazy}", chars.describe());
                match capture {
                    Some(Slot::Name) => format!("NAME({run})"),
                    Some(Slot::Key) => format!("KEY({run})"),
                    Some(Slot::Value) => format!("VALUE({run})"),
                    None => run,
                }
            }
        }
    }

    pub(super) fn takes(&self, c: char) -> bool {
        match self {
            Self::Run { chars, .. } => chars.contains(c),
            Self::Maybe(text) => text.starts_with(c),
            Self::Lit(_) | Self::Boundary => false,
        }
    }
}

pub(super) fn pattern(items: &[Item]) -> Pattern {
    Pattern(items.iter().map(Item::atom).collect())
}

pub(super) fn describe(items: &[Item]) -> String {
    items
        .iter()
        .map(Item::describe)
        .collect::<Vec<_>>()
        .join(" ")
}

/// A pattern's alternatives, each a sequence of pieces, in the order the `regex` module tries them.
pub(super) type Branches = Vec<Vec<Item>>;

#[derive(Clone, Debug, Default)]
pub(super) struct Captures(pub(super) Vec<(usize, Slot)>);

impl Captures {
    fn slot(&self, group: usize) -> Option<Slot> {
        self.0
            .iter()
            .find(|(number, _)| *number == group)
            .map(|(_, slot)| *slot)
    }
}

pub(super) fn lower(regex: &Regex, captures: &Captures) -> Result<Branches, Vec<Refused>> {
    let mut refused = Vec::new();
    if !regex.flags.is_empty() {
        refused.push(Refused::new(
            Construct::InlineFlags,
            format!("inline flags (?{})", regex.flags),
        ));
    }
    let mut lowering = Lowering {
        captures,
        refused: &mut refused,
    };
    let branches = lowering.node(&regex.node, vec![Vec::new()]);
    if refused.is_empty() {
        Ok(branches)
    } else {
        Err(refused)
    }
}

pub(super) fn literals(texts: &[String]) -> Branches {
    texts
        .iter()
        .map(|text| vec![Item::Lit(text.clone())])
        .collect()
}

struct Lowering<'a> {
    captures: &'a Captures,
    refused: &'a mut Vec<Refused>,
}

impl Lowering<'_> {
    fn refuse(&mut self, construct: Construct, detail: impl Into<String>) {
        self.refused.push(Refused::new(construct, detail));
    }

    fn node(&mut self, node: &Node, branches: Branches) -> Branches {
        match node {
            Node::One(Set::Char(c)) => append(branches, &Item::Lit(c.to_string())),
            Node::One(set) => self.run(set, (1, Some(1)), true, branches),
            Node::Look(Look::WordBoundary) => append(branches, &Item::Boundary),
            Node::Look(Look::NotWordBoundary) => {
                self.refuse(Construct::NotWordBoundary, "\\B");
                branches
            }
            Node::Look(Look::Start) => {
                self.refuse(Construct::StartOfText, "^ or \\A");
                branches
            }
            Node::Look(Look::Dollar | Look::End) => {
                self.refuse(Construct::EndOfText, "$, \\Z or \\z");
                branches
            }
            Node::Around {
                behind, negated, ..
            } => {
                let (construct, what) = match (behind, negated) {
                    (_, true) => (Construct::NegativeLookAround, "a negative look-around"),
                    (true, false) => (Construct::LookBehind, "a lookbehind"),
                    (false, false) => (Construct::LookAhead, "a lookahead"),
                };
                self.refuse(construct, what);
                branches
            }
            Node::Group(Some(group), inner) => match self.captures.slot(*group) {
                Some(slot) => self.captured(inner, slot, branches),
                None => self.node(inner, branches),
            },
            Node::Group(None, inner) => self.node(inner, branches),
            Node::Cat(nodes) => nodes
                .iter()
                .fold(branches, |branches, node| self.node(node, branches)),
            Node::Alt(alternatives) => {
                let mut ways = Vec::new();
                for alternative in alternatives {
                    ways.extend(self.node(alternative, vec![Vec::new()]));
                }
                self.then(branches, &ways, false)
            }
            Node::Repeat {
                node: inner,
                min,
                max,
                kind,
            } => self.repeat(inner, (*min, *max), *kind, branches),
            Node::Backref(group) => {
                self.refuse(
                    Construct::Backreference,
                    format!("a backreference to group {group}"),
                );
                branches
            }
            Node::Other(other, _) => {
                self.refuse(Construct::OtherRegex, other_name(*other));
                branches
            }
        }
    }

    fn run(
        &mut self,
        set: &Set,
        (min, max): (u16, Option<u16>),
        greedy: bool,
        branches: Branches,
    ) -> Branches {
        match chars(set) {
            Ok(chars) => append(
                branches,
                &Item::Run {
                    chars,
                    min,
                    max,
                    greedy,
                    capture: None,
                },
            ),
            Err(refused) => {
                self.refused.push(refused);
                branches
            }
        }
    }

    fn captured(&mut self, inner: &Node, slot: Slot, branches: Branches) -> Branches {
        let before = self.refused.len();
        let lowered = self.node(inner, vec![Vec::new()]);
        if self.refused.len() > before {
            return branches;
        }
        let run = match lowered.as_slice() {
            [single] => match single.as_slice() {
                [Item::Run {
                    chars,
                    min,
                    max,
                    greedy,
                    capture: None,
                }] => Some(Item::Run {
                    chars: chars.clone(),
                    min: *min,
                    max: *max,
                    greedy: *greedy,
                    capture: Some(slot),
                }),
                _ => None,
            },
            _ => None,
        };
        match run {
            Some(run) => append(branches, &run),
            None => {
                self.refuse(
                    Construct::Capture,
                    format!("the {slot:?} group is not one run of a class"),
                );
                branches
            }
        }
    }

    fn repeat(
        &mut self,
        inner: &Node,
        (min, max): (u32, Option<u32>),
        kind: Quantifier,
        branches: Branches,
    ) -> Branches {
        if kind == Quantifier::Possessive {
            self.refuse(Construct::Possessive, "a possessive repeat");
            return branches;
        }
        let greedy = kind == Quantifier::Greedy;
        if let Some(set) = one(inner) {
            if let (Set::Char(c), 0, Some(1), true) = (set, min, max, greedy) {
                return append(branches, &Item::Maybe(c.to_string()));
            }
            let (Ok(min), Ok(max)) = (u16::try_from(min), max.map(u16::try_from).transpose())
            else {
                self.refuse(Construct::LongRepeat, "a repeat bound above 65,535");
                return branches;
            };
            return self.run(set, (min, max), greedy, branches);
        }
        if (min, max, greedy) != (0, Some(1), true) {
            self.refuse(
                Construct::NestedRepeat,
                "a repeat of a group, other than an optional one",
            );
            return branches;
        }
        if let Some(text) = literal(inner).filter(|text| !text.is_empty()) {
            return append(branches, &Item::Maybe(text));
        }
        // `(?:A|B)?`: the group's alternatives, then nothing, as a greedy `?` tries them.
        let before = self.refused.len();
        let ways = self.node(inner, vec![Vec::new()]);
        if self.refused.len() > before {
            return branches;
        }
        self.then(branches, &ways, true)
    }

    /// Each branch followed by each way, then by nothing when `optional`, in the order the module
    /// tries them: every way after one branch before the next branch.
    fn then(&mut self, branches: Branches, ways: &Branches, optional: bool) -> Branches {
        let mut out = Vec::new();
        for branch in branches {
            for way in ways {
                out.extend(way.iter().fold(vec![branch.clone()], append));
            }
            if optional {
                out.push(branch);
            }
            if out.len() > MAX_ALTERNATIVES {
                self.refuse(
                    Construct::Alternation,
                    format!("more than {MAX_ALTERNATIVES} alternatives"),
                );
                out.truncate(MAX_ALTERNATIVES);
                break;
            }
        }
        out
    }
}

fn one(node: &Node) -> Option<&Set> {
    match node {
        Node::One(set) => Some(set),
        Node::Group(None, inner) => one(inner),
        Node::Cat(nodes) if nodes.len() == 1 => nodes.first().and_then(one),
        _ => None,
    }
}

fn literal(node: &Node) -> Option<String> {
    match node {
        Node::One(Set::Char(c)) => Some(c.to_string()),
        Node::Group(None, inner) => literal(inner),
        Node::Cat(nodes) => nodes.iter().map(literal).collect(),
        _ => None,
    }
}

fn append(mut branches: Branches, item: &Item) -> Branches {
    for branch in &mut branches {
        match (branch.last_mut(), item) {
            (Some(Item::Lit(before)), Item::Lit(text)) => before.push_str(text),
            _ => branch.push(item.clone()),
        }
    }
    branches
}

fn other_name(other: Other) -> &'static str {
    match other {
        Other::Atomic => "an atomic group",
        Other::BranchReset => "a branch reset group",
        Other::Conditional => "a conditional",
        Other::Fuzzy => "fuzzy matching",
        Other::GroupCall => "a group call",
        Other::Keep => "the escape \\K",
        Other::SearchAnchor => "the escape \\G",
        Other::Grapheme => "the escape \\X",
        Other::LineBreak => "the escape \\R",
        Other::WordStart => "the escape \\m",
        Other::WordEnd => "the escape \\M",
        Other::Fail => "the verb (*FAIL)",
        Other::Prune => "the verb (*PRUNE)",
        Other::Skip => "the verb (*SKIP)",
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Open {
    pub(super) slack: Vec<Item>,
    pub(super) marker: String,
    pub(super) header: Vec<Item>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Close {
    pub(super) trailer: Vec<Item>,
    pub(super) marker: String,
    pub(super) slack: Vec<Item>,
}

pub(super) fn split_open(branch: &[Item]) -> Result<Open, Refused> {
    let lead = branch.iter().take_while(|item| item.is_slack()).count();
    match branch.get(lead) {
        Some(Item::Lit(marker)) => Ok(Open {
            slack: branch[..lead].to_vec(),
            marker: marker.clone(),
            header: branch[lead + 1..].to_vec(),
        }),
        _ => Err(Refused::new(
            Construct::NoLiteral,
            "an open whose first piece after whitespace is not literal text",
        )),
    }
}

pub(super) fn split_close(branch: &[Item]) -> Result<Close, Refused> {
    let tail = branch
        .iter()
        .rev()
        .take_while(|item| item.is_slack())
        .count();
    let at = branch.len() - tail;
    match at.checked_sub(1).map(|last| (last, branch.get(last))) {
        Some((last, Some(Item::Lit(marker)))) => Ok(Close {
            trailer: branch[..last].to_vec(),
            marker: marker.clone(),
            slack: branch[at..].to_vec(),
        }),
        _ => Err(Refused::new(
            Construct::NoLiteral,
            "a close whose last piece before whitespace is not literal text",
        )),
    }
}

/// An optional literal spells two, the one with it first, as a greedy `?` tries.
pub(super) fn anchor_literals(branches: &Branches) -> Result<Vec<String>, Refused> {
    let mut out: Vec<String> = Vec::new();
    for branch in branches {
        let mut spelled = vec![String::new()];
        for item in branch {
            match item {
                Item::Lit(text) => {
                    for prefix in &mut spelled {
                        prefix.push_str(text);
                    }
                }
                Item::Maybe(text) => {
                    spelled = spelled
                        .into_iter()
                        .flat_map(|prefix| [format!("{prefix}{text}"), prefix])
                        .collect();
                }
                Item::Run { .. } | Item::Boundary => {
                    return Err(Refused::new(
                        Construct::AnchorNotFinite,
                        "a start anchor pattern that is not literal text",
                    ))
                }
            }
            if out.len() + spelled.len() > MAX_ALTERNATIVES {
                return Err(Refused::new(
                    Construct::AnchorNotFinite,
                    format!("a start anchor pattern of more than {MAX_ALTERNATIVES} literals"),
                ));
            }
        }
        for text in spelled {
            if text.is_empty() {
                return Err(Refused::new(
                    Construct::AnchorNotFinite,
                    "a start anchor pattern that matches empty text",
                ));
            }
            if !out.contains(&text) {
                out.push(text);
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Tag {
    pub(super) tag: Vec<Item>,
    pub(super) ends: Vec<EndItems>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct EndItems {
    pub(super) consume: Vec<Item>,
    pub(super) ahead: Vec<Item>,
}

#[derive(Clone, Debug, Default)]
struct Way {
    end: EndItems,
    looked: bool,
}

/// A way the lowering refuses is left out of the ends, and the tag is there when the pieces through
/// the value lowered, so what is left can still be checked.
pub(super) fn lower_tag(
    regex: &Regex,
    captures: &Captures,
    value: usize,
) -> (Option<Tag>, Vec<Refused>) {
    let mut refused = Vec::new();
    if !regex.flags.is_empty() {
        refused.push(Refused::new(
            Construct::InlineFlags,
            format!("inline flags (?{})", regex.flags),
        ));
    }
    let mut sequence = Vec::new();
    flatten(&regex.node, &mut sequence);
    let at = sequence
        .iter()
        .position(|node| matches!(node, Node::Group(Some(group), _) if *group == value));
    let Some(at) = at else {
        refused.push(Refused::new(
            Construct::TagPattern,
            "a value that is not captured in every match, outside alternatives and repeats",
        ));
        return (None, refused);
    };
    let mut lowering = Lowering {
        captures,
        refused: &mut refused,
    };
    let before = lowering.refused.len();
    let mut branches = vec![Vec::new()];
    for node in &sequence[..=at] {
        branches = lowering.node(node, branches);
    }
    let lowered = lowering.refused.len() == before;
    if branches.len() > 1 {
        lowering.refuse(
            Construct::TagPattern,
            "alternatives that differ before the value",
        );
    }
    let mut ways = vec![Way::default()];
    for node in &sequence[at + 1..] {
        ways = lowering.end(node, ways);
    }
    let tag = match branches.as_slice() {
        [tag] if lowered => Some(Tag {
            tag: tag.clone(),
            ends: ways.into_iter().map(|way| way.end).collect(),
        }),
        _ => None,
    };
    (tag, refused)
}

fn flatten<'n>(node: &'n Node, out: &mut Vec<&'n Node>) {
    match node {
        Node::Cat(nodes) => nodes.iter().for_each(|node| flatten(node, out)),
        Node::Group(None, inner) => flatten(inner, out),
        other => out.push(other),
    }
}

fn alternatives(node: &Node) -> Vec<&Node> {
    match node {
        Node::Group(None, inner) => alternatives(inner),
        Node::Cat(nodes) => match nodes.as_slice() {
            [only] => alternatives(only),
            _ => vec![node],
        },
        Node::Alt(nodes) => nodes.iter().flat_map(alternatives).collect(),
        other => vec![other],
    }
}

fn joined(mut items: Vec<Item>, piece: &[Item]) -> Vec<Item> {
    for item in piece {
        match (items.last_mut(), item) {
            (Some(Item::Lit(before)), Item::Lit(text)) => before.push_str(text),
            _ => items.push(item.clone()),
        }
    }
    items
}

impl Lowering<'_> {
    /// A lookahead is last in a way; a way through a construct the lowering refuses is left out.
    fn end(&mut self, node: &Node, ways: Vec<Way>) -> Vec<Way> {
        match node {
            Node::Cat(nodes) => nodes.iter().fold(ways, |ways, node| self.end(node, ways)),
            Node::Group(None, inner) => self.end(inner, ways),
            Node::Alt(alternatives) => {
                let mut out = Vec::new();
                for way in ways {
                    for alternative in alternatives {
                        out.extend(self.end(alternative, vec![way.clone()]));
                    }
                    if out.len() > MAX_ALTERNATIVES {
                        break;
                    }
                }
                self.capped(out)
            }
            Node::Around {
                behind: false,
                negated: false,
                node: inner,
            } => {
                let ways = self.not_looked(ways, "a lookahead after a lookahead");
                let mut looks = Vec::new();
                for alternative in alternatives(inner) {
                    let before = self.refused.len();
                    let lowered = self.node(alternative, vec![Vec::new()]);
                    if self.refused.len() == before {
                        looks.extend(lowered);
                    }
                }
                let out = ways
                    .into_iter()
                    .flat_map(|way| {
                        looks.iter().map(move |look| Way {
                            end: EndItems {
                                consume: way.end.consume.clone(),
                                ahead: look.clone(),
                            },
                            looked: true,
                        })
                    })
                    .collect();
                self.capped(out)
            }
            other => {
                let ways =
                    self.not_looked(ways, "a lookahead with more of the value's end after it");
                let before = self.refused.len();
                let pieces = self.node(other, vec![Vec::new()]);
                if self.refused.len() > before {
                    return Vec::new();
                }
                let out = ways
                    .into_iter()
                    .flat_map(|way| {
                        pieces.iter().map(move |piece| Way {
                            end: EndItems {
                                consume: joined(way.end.consume.clone(), piece),
                                ahead: Vec::new(),
                            },
                            looked: false,
                        })
                    })
                    .collect();
                self.capped(out)
            }
        }
    }

    fn capped(&mut self, mut ways: Vec<Way>) -> Vec<Way> {
        if ways.len() > MAX_ALTERNATIVES {
            self.refuse(
                Construct::Alternation,
                format!("more than {MAX_ALTERNATIVES} ways a value ends"),
            );
            ways.truncate(MAX_ALTERNATIVES);
        }
        ways
    }

    fn not_looked(&mut self, ways: Vec<Way>, what: &str) -> Vec<Way> {
        if ways.iter().any(|way| way.looked) {
            self.refuse(Construct::LookAhead, what);
        }
        ways.into_iter().filter(|way| !way.looked).collect()
    }
}
