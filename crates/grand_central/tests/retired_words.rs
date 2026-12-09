//! The words that the policy spec retires, kept out of the repository.
//!
//! `retired_words/words.txt` lists each word, what a spec writes in its place
//! and the forms in which a row of text holds it. A public name of the crate
//! that serves a word alone stands under it as a form. This program reads the
//! repository against the list: code, comments and pages alike. Four things are
//! held:
//!
//! - the list reads: a row is a comment, an allowed file, a word, or under a
//!   word a form of it or a keep row, and the reader refuses any other;
//! - no file holds a word that the list marks `retired`. A form is plain text
//!   and reads no structure, so it may find its word in a text that stays: a
//!   keep row under the word names that text with its reason, and the program
//!   passes over a form of the word that starts inside it. What else the row
//!   holds is still found;
//! - a word that the list marks `standing` still stands in some file. The
//!   spec's reader still takes such a word. The change that removes its last
//!   row marks it `retired`, or this program fails, so a word that has gone
//!   cannot come back unseen;
//! - each file that the list allows is a file of the repository, each folder
//!   that it holds a form to holds one, and each keep row keeps a form that
//!   the program found, so no row of the list outlives what it names.
//!
//! The page of the full spec is allowed for one section alone, the one that
//! names what changed against main. The rest of the page is the layout that
//! stays: the program reads it too, and no form may find a word there.
//!
//! The files read are the ones that git tracks or would add under the
//! repository's root, two folders above the crate's. A path that git lists and
//! that is no file there is passed over: a file that the working tree deleted,
//! a submodule's folder, a link to a folder or to nothing. A file that does not
//! read fails the program, and so does a path that it cannot look at.
//!
//! The program runs with the crate's tests, and the hosted CI runs those for a
//! pull request only where it changes a path of the crate's shard. A retired
//! word can come back through any path, so the hosted CI also runs this
//! program for every pull request, built by itself: the step stands in the Go
//! FFI job of `.github/workflows/pr-test-rust.yml`. For that the program keeps
//! to the standard library: `rustc --test` builds the one file with no crate
//! and no dependency behind it.
//!
//! The case `where_each_word_stands` writes every row that holds a word: the
//! work list of a change that retires one. It runs by name:
//!
//! ```text
//! cargo test -p smg-grand-central --test retired_words -- --ignored --nocapture
//! ```

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::{
    fs,
    io::{self, Write},
    path::Path,
    process::Command,
    sync::LazyLock,
};

/// The list, as the crate holds it.
const LIST: &str = include_str!("retired_words/words.txt");

/// The list's path from the repository's root: a failure names it.
const LIST_PATH: &str = "crates/grand_central/tests/retired_words/words.txt";

/// The mark at a form's start or end: no letter, digit or underscore stands
/// there.
const EDGE: &str = "\\b";

/// The two bytes of a form that stand for an index of any text: they find
/// `[]`, `[0]` and `[N]` alike.
const INDEX: &[u8] = b"[]";

/// The two bytes of a form that stand for one letter, digit or underscore: a
/// name starts there, and no block.
const LETTER: &[u8] = b"\\w";

/// The two bytes of a form that stand for any text of the row, or for none:
/// what follows them is found wherever the row holds it behind them.
const RUN: &[u8] = b"\\*";

/// What the reader says of a row that is none of the list's five kinds.
const NO_ROW: &str = "a row is a comment, `allow | <path> | <why>`, \
                      `<state> | <word> | <what stands in its place>`, or under four spaces a form or \
                      `keep | <path> | <text> | <why>`";

/// The list, read once.
static LISTED: LazyLock<List<'static>> =
    LazyLock::new(|| List::read(LIST).expect("the list of retired words reads"));

/// The repository, read once against the list.
static HELD: LazyLock<Held> = LazyLock::new(|| Held::read(&LISTED));

/// Whether a file may still hold a word.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// The spec's reader still takes the word, and files still hold it.
    Standing,
    /// No file may hold the word.
    Retired,
}

impl State {
    /// The state that the list writes as `word`.
    fn read(word: &str) -> Option<Self> {
        match word {
            "standing" => Some(Self::Standing),
            "retired" => Some(Self::Retired),
            _ => None,
        }
    }

    /// The state as the list writes it.
    fn written(self) -> &'static str {
        match self {
            Self::Standing => "standing",
            Self::Retired => "retired",
        }
    }
}

/// One form of a word: the text that a row holds.
struct Form<'a> {
    /// The form as the list writes it.
    written: &'a str,
    /// Its bytes without the marks at its ends. A space stands for no space or
    /// for several spaces and tabs, and a brace for that brace written once
    /// or twice. The two bytes `[]` stand for an index of any text, the two
    /// bytes `\w` for one letter, digit or underscore, and the two bytes `\*`
    /// for any text of the row.
    bytes: &'a [u8],
    /// No letter, digit or underscore stands before it.
    starts_a_word: bool,
    /// No letter, digit or underscore stands after it.
    ends_a_word: bool,
    /// The folder that the form is held to, with its closing slash: it stands
    /// in the files under that folder alone. `None`: it stands in every file.
    under: Option<&'a str>,
}

impl<'a> Form<'a> {
    /// Reads a form's row: the form, then ` | ` and a folder where it is held
    /// to one. An `Err` says why the finder cannot look for it: the finder
    /// asks its table about a form's first two bytes as they are written.
    fn read(row: &'a str) -> Result<Self, String> {
        let (written, under) = match row.split_once(" | ") {
            Some((written, folder)) => (written, Some(folder)),
            None => (row, None),
        };
        if under.is_some_and(|folder| !folder.ends_with('/')) {
            return Err(format!(
                "the folder of the form `{written}` does not end with `/`"
            ));
        }
        let (starts_a_word, rest) = match written.strip_prefix(EDGE) {
            Some(rest) => (true, rest),
            None => (false, written),
        };
        let (ends_a_word, rest) = match rest.strip_suffix(EDGE) {
            Some(rest) => (true, rest),
            None => (false, rest),
        };
        let bytes = rest.as_bytes();
        // A mark that holds one of the first two bytes: a space, an index that
        // opens the form, a letter mark or a run mark that starts at either
        // byte. A backslash that starts no mark is plain text.
        let mark_at = |at: usize| {
            let two = bytes.get(at..at + 2);
            two == Some(LETTER) || two == Some(RUN)
        };
        let marked = bytes.len() < 2
            || bytes[..2].contains(&b' ')
            || bytes.starts_with(INDEX)
            || mark_at(0)
            || mark_at(1);
        if marked {
            return Err(format!(
                "the form `{written}` does not start with two plain bytes: no space, no `[]`, no `\\w`, \
                 no `\\*`"
            ));
        }
        Ok(Self {
            written,
            bytes,
            starts_a_word,
            ends_a_word,
            under,
        })
    }

    /// Whether the form is looked for in the file at `path`.
    fn reads(&self, path: &str) -> bool {
        self.under.is_none_or(|folder| path.starts_with(folder))
    }

    /// Whether the form stands in `text` from the byte `at` on.
    fn stands_at(&self, text: &[u8], at: usize) -> bool {
        if self.starts_a_word && at > 0 && in_a_word(text[at - 1]) {
            return false;
        }
        self.rest_stands(self.bytes, text, at)
    }

    /// Whether `rest`, what is left of the form's bytes, stands in `text`
    /// from the byte `to` on, with the edge that the form asks for behind it.
    fn rest_stands(&self, mut rest: &[u8], text: &[u8], mut to: usize) -> bool {
        loop {
            rest = match rest {
                [] => {
                    return !(self.ends_a_word
                        && text.get(to).is_some_and(|after| in_a_word(*after)));
                }
                [b' ', rest @ ..] => {
                    while matches!(text.get(to), Some(b' ' | b'\t')) {
                        to += 1;
                    }
                    rest
                }
                [b'\\', b'w', rest @ ..] => {
                    if !text.get(to).is_some_and(|held| in_a_word(*held)) {
                        return false;
                    }
                    to += 1;
                    rest
                }
                [b'\\', b'*', rest @ ..] => {
                    // Any text of the row, or none: the rest of the form may
                    // stand at each byte from here to the row's end.
                    let row = text[to..].iter().take_while(|byte| **byte != b'\n');
                    let end = to + row.count();
                    return (to..=end).any(|from| self.rest_stands(rest, text, from));
                }
                [b'[', b']', rest @ ..] => {
                    if text.get(to) != Some(&b'[') {
                        return false;
                    }
                    let Some(behind) = behind_index(text, to + 1) else {
                        return false;
                    };
                    to = behind;
                    rest
                }
                [byte, rest @ ..] => {
                    if text.get(to) != Some(byte) {
                        return false;
                    }
                    to += 1;
                    // A brace stands for that brace written once or twice: a
                    // `format!` text writes each brace twice.
                    let twice = matches!(byte, b'{' | b'}') && text.get(to) == Some(byte);
                    if twice && self.rest_stands(rest, text, to + 1) {
                        return true;
                    }
                    rest
                }
            };
        }
    }
}

/// Whether a byte is a letter, a digit or an underscore.
fn in_a_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// The place behind the bracket that closes an index, where `text` holds one
/// from the byte `at` on and closes it in the same row.
fn behind_index(text: &[u8], at: usize) -> Option<usize> {
    let rest = text.get(at..)?;
    let closes = rest.iter().position(|byte| matches!(byte, b']' | b'\n'))?;
    (rest[closes] == b']').then_some(at + closes + 1)
}

/// One word of the list.
struct Word<'a> {
    /// The list's row that names it, counted from one.
    row: usize,
    state: State,
    /// The word, as the list names it.
    name: &'a str,
    /// What a spec writes in its place.
    instead: &'a str,
    /// The forms in which a row of text holds it.
    forms: Vec<Form<'a>>,
}

/// One keep row of the list: a text of one file that stays, though a form of
/// the row's word finds the word in it.
struct Keep<'a> {
    /// The list's row that writes it, counted from one.
    row: usize,
    /// The place in the list of the word that it stands under.
    word: usize,
    /// The file, by its path from the repository's root.
    path: &'a str,
    /// The text that stays: a form of the word that starts inside it is
    /// passed over. It is not blank.
    text: &'a str,
}

/// The list, read.
#[derive(Default)]
struct List<'a> {
    /// The files that may name retired words, each by its path from the
    /// repository's root.
    allowed: Vec<&'a str>,
    /// The texts that stay though a form finds a word in them.
    kept: Vec<Keep<'a>>,
    words: Vec<Word<'a>>,
}

impl<'a> List<'a> {
    /// Reads a list. An `Err` names the row that the reader does not
    /// understand.
    fn read(text: &'a str) -> Result<Self, String> {
        let mut list = Self::default();
        for (at, line) in text.lines().enumerate() {
            let row = at + 1;
            list.take(row, line.trim_end())
                .map_err(|why| format!("row {row}: {why}"))?;
        }
        Ok(list)
    }

    /// Takes one row of the list.
    fn take(&mut self, row: usize, entry: &'a str) -> Result<(), String> {
        if entry.is_empty() || entry.starts_with('#') {
            return Ok(());
        }
        if let Some(under) = entry.strip_prefix("    ") {
            // Under a word: a keep row, or a form.
            return match under.split(" | ").collect::<Vec<_>>()[..] {
                ["keep", path, text, _] => self.take_keep(row, path, text),
                _ => self.take_form(Form::read(under)?),
            };
        }
        match entry.split(" | ").collect::<Vec<_>>()[..] {
            ["allow", path, _] => self.allowed.push(path),
            [state, name, instead] => {
                let state = State::read(state)
                    .ok_or_else(|| format!("a state is `standing` or `retired`, not `{state}`"))?;
                self.words.push(Word {
                    row,
                    state,
                    name,
                    instead,
                    forms: Vec::new(),
                });
            }
            _ => return Err(NO_ROW.to_owned()),
        }
        Ok(())
    }

    /// Takes a form of the last word. A list holds a form once: the same bytes
    /// under two words would give each of their rows to both. A row may still
    /// hold forms of two words, where one form is a part of another.
    fn take_form(&mut self, form: Form<'a>) -> Result<(), String> {
        let known = self.words.iter().flat_map(|word| &word.forms);
        if known.into_iter().any(|other| other.bytes == form.bytes) {
            return Err(format!("the form `{}` stands twice", form.written));
        }
        let Some(word) = self.words.last_mut() else {
            return Err("a form stands before any word".to_owned());
        };
        word.forms.push(form);
        Ok(())
    }

    /// Takes a keep row of the last word: the text of one file that stays. A
    /// blank text would name nothing.
    fn take_keep(&mut self, row: usize, path: &'a str, text: &'a str) -> Result<(), String> {
        if text.trim().is_empty() {
            return Err("a keep row names the text that stays".to_owned());
        }
        let Some(word) = self.words.len().checked_sub(1) else {
            return Err("a keep row stands before any word".to_owned());
        };
        let keep = Keep {
            row,
            word,
            path,
            text,
        };
        self.kept.push(keep);
        Ok(())
    }
}

/// One row of a text that holds a form.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Stand {
    /// The word's place in the list.
    word: usize,
    /// The form's place under its word.
    form: usize,
    /// The row, counted from one.
    row: usize,
}

/// The two bytes that a form starts with, as one number.
#[inline(always)]
fn start(first: u8, second: u8) -> usize {
    ((first as usize) << 8) | (second as usize)
}

/// The forms of a list, laid out to be found in one pass over a text.
struct Finder<'a> {
    list: &'a List<'a>,
    /// For each two bytes, the group of the forms that start with them,
    /// counted from one. Nought: no form does.
    group_of: Vec<usize>,
    /// Each group: its forms, each by its word's place in the list and its own
    /// place under the word.
    groups: Vec<Vec<(usize, usize)>>,
}

impl<'a> Finder<'a> {
    /// Lays out the forms of a list.
    fn of(list: &'a List<'a>) -> Self {
        let mut finder = Self {
            list,
            group_of: vec![0; 1 << 16],
            groups: Vec::new(),
        };
        for (word, entry) in list.words.iter().enumerate() {
            for (form, shape) in entry.forms.iter().enumerate() {
                let start = start(shape.bytes[0], shape.bytes[1]);
                if finder.group_of[start] == 0 {
                    finder.groups.push(Vec::new());
                    finder.group_of[start] = finder.groups.len();
                }
                finder.groups[finder.group_of[start] - 1].push((word, form));
            }
        }
        finder
    }

    /// Each row of the file at `path` that holds a form, once a form and row:
    /// the one scan of every file. A form that is held to a folder stands in
    /// the files under it alone. A form that starts inside the text of a keep
    /// row of its own word and of that file is passed over, and `kept` counts
    /// it under the keep row's place in the list. What else the row holds is
    /// still found: another word, and the same word outside that text.
    fn stands_under(&self, path: &str, text: &[u8], kept: &mut [usize]) -> Vec<Stand> {
        let keeps = self.list.kept.iter().enumerate();
        let keeps: Vec<(usize, &Keep<'_>)> = keeps.filter(|(_, keep)| keep.path == path).collect();
        self.scan(text, |word, form, at| {
            if !form.reads(path) {
                return false;
            }
            let mut of_the_word = keeps.iter().filter(|(_, keep)| keep.word == word);
            let keep = of_the_word.find(|(_, keep)| covers(text, keep.text.as_bytes(), at));
            if let Some((place, _)) = keep {
                kept[*place] += 1;
            }
            keep.is_none()
        })
    }

    /// Each row of `text` that holds a form, once a form and row, whatever
    /// folder a form is held to and whatever the list keeps.
    fn stands(&self, text: &[u8]) -> Vec<Stand> {
        self.scan(text, |_, _, _| true)
    }

    /// Each row of `text` that holds a form that `takes` takes, once a form
    /// and row. `takes` is asked about a word's place in the list, a form of
    /// the word and the byte that the form starts at.
    ///
    /// The loop reads every byte of the repository in a build that is not
    /// optimized: it asks one table about each two bytes, and looks at a form
    /// only where one starts so.
    fn scan(
        &self,
        text: &[u8],
        mut takes: impl FnMut(usize, &Form<'_>, usize) -> bool,
    ) -> Vec<Stand> {
        let group_of: &[usize] = &self.group_of;
        let mut stands = Vec::new();
        let last = text.len().saturating_sub(1);
        let (mut at, mut row) = (0, 1);
        while at < last {
            let byte = text[at];
            if byte == b'\n' {
                row += 1;
            } else {
                let group = group_of[start(byte, text[at + 1])];
                if group != 0 {
                    self.stands_at(text, (at, row), group, &mut takes, &mut stands);
                }
            }
            at += 1;
        }
        stands
    }

    /// Takes each form of one group that stands in `text` from the byte `at`
    /// of the row `row` on. The stands come in the order of their rows, so one
    /// that this row gave already is among the last.
    fn stands_at(
        &self,
        text: &[u8],
        (at, row): (usize, usize),
        group: usize,
        takes: &mut impl FnMut(usize, &Form<'_>, usize) -> bool,
        stands: &mut Vec<Stand>,
    ) {
        for &(word, form) in &self.groups[group - 1] {
            let stand = Stand { word, form, row };
            let given = || {
                let of_the_row = stands.iter().rev().take_while(|held| held.row == row);
                of_the_row.into_iter().any(|held| *held == stand)
            };
            let shape = &self.list.words[word].forms[form];
            if shape.stands_at(text, at) && !given() && takes(word, shape, at) {
                stands.push(stand);
            }
        }
    }
}

/// Whether the byte `at` of `text` lies inside `kept`, a text that is not
/// blank and holds no line feed: one that starts at that byte, or before it by
/// less than its own length.
fn covers(text: &[u8], kept: &[u8], at: usize) -> bool {
    let first = at.saturating_sub(kept.len() - 1);
    (first..=at).any(|from| text[from..].starts_with(kept))
}

/// What the repository holds of a list's words.
#[derive(Default)]
struct Held {
    /// Each file that git lists and that the working tree holds, by its path
    /// from the repository's root. An allowed file is among them.
    paths: Vec<String>,
    /// How many files were read.
    files: usize,
    /// Each row that holds a form, under its file's path from the repository's
    /// root. A form that the list keeps is not among them.
    stands: Vec<(String, Stand)>,
    /// Each row of the full spec's page that holds a form, but for the page's
    /// section of changes.
    stays: Vec<Stand>,
    /// How many forms each keep row of the list kept.
    kept: Vec<usize>,
}

impl Held {
    /// What is held of a list's words before any file is read.
    fn of(list: &List<'_>) -> Self {
        Self {
            kept: vec![0; list.kept.len()],
            ..Self::default()
        }
    }

    /// Reads the repository against a list. An allowed file is held, and not
    /// read. The page of the full spec is allowed for its section of changes
    /// alone, so it is read.
    fn read(list: &List<'_>) -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let finder = Finder::of(list);
        let mut held = Self::of(list);
        for path in files(&root) {
            let file = root.join(&path);
            let is_file = is_a_file(&file)
                .map_err(|error| format!("{path}: {error}"))
                .expect("the program can look at a path of the repository");
            if !is_file {
                continue;
            }
            if path == FULL_SPEC || !list.allowed.contains(&path.as_str()) {
                let text = fs::read(&file)
                    .map_err(|error| format!("{path}: {error}"))
                    .expect("a file of the repository reads");
                held.take(&finder, &path, &text);
            }
            held.paths.push(path);
        }
        held
    }

    /// Takes a file that is read: `text` is what the file at `path` holds.
    /// Every file goes through the one scan, with the list's keep rows. The
    /// page of the full spec, where the list allows it, is scanned without its
    /// section of changes, and its rows are held apart: they are rows of the
    /// layout that stays.
    fn take(&mut self, finder: &Finder<'_>, path: &str, text: &[u8]) {
        self.files += 1;
        if path == FULL_SPEC && finder.list.allowed.contains(&path) {
            let page = std::str::from_utf8(text).expect("the page of the full spec is UTF-8");
            let stays = without_section(page, CHANGES);
            self.stays = finder.stands_under(path, stays.as_bytes(), &mut self.kept);
        } else {
            let stands = finder.stands_under(path, text, &mut self.kept);
            let stands = stands.into_iter();
            self.stands
                .extend(stands.map(|stand| (path.to_owned(), stand)));
        }
    }
}

/// Whether a path that git lists is a file. What is no file holds no row: a
/// file that the working tree deleted, a submodule's folder, a link to a
/// folder or to nothing. A lookup that fails for any other reason is handed
/// on, so a file that the program cannot look at is never passed over.
fn is_a_file(path: &Path) -> io::Result<bool> {
    match fs::metadata(path) {
        Ok(found) => Ok(found.is_file()),
        // The working tree deleted the file, or put a file where its folder
        // stood.
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error),
    }
}

/// The repository's files, each by its path from the root: the ones that git
/// tracks or would add.
fn files(root: &Path) -> Vec<String> {
    let listed = Command::new("git")
        .args([
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
        ])
        .current_dir(root)
        .output()
        .expect("git runs: the check reads the files that git lists");
    assert!(
        listed.status.success(),
        "`git ls-files` under {}: {}",
        root.display(),
        String::from_utf8_lossy(&listed.stderr)
    );
    let listed = String::from_utf8(listed.stdout)
        .expect("git names each path in UTF-8: the check names a file by its path");
    paths(&listed)
}

/// The paths of a listing that git wrote with a NUL behind each: each path
/// once, in order. Git lists a path that a merge stopped on once for each of
/// its stages.
fn paths(listed: &str) -> Vec<String> {
    let mut paths: Vec<String> = listed
        .split('\0')
        .filter(|path| !path.is_empty())
        .map(str::to_owned)
        .collect();
    paths.sort_unstable();
    paths.dedup();
    paths
}

/// Each row that holds a retired word, as a failure says it.
fn retired_rows(list: &List<'_>, stands: &[(String, Stand)]) -> Vec<String> {
    stands
        .iter()
        .map(|(path, stand)| (path, stand, &list.words[stand.word]))
        .filter(|(_, _, word)| word.state == State::Retired)
        .map(|(path, stand, word)| {
            let (row, form) = (stand.row, word.forms[stand.form].written);
            let (name, instead) = (word.name, word.instead);
            format!("  {path}:{row}: {name}, found as `{form}`. A spec now writes: {instead}")
        })
        .collect()
}

/// Each standing word that no row holds any more, as a failure says it. A word
/// with no form is left out: no row could hold it.
fn gone(list: &List<'_>, stands: &[(String, Stand)]) -> Vec<String> {
    list.words
        .iter()
        .enumerate()
        .filter(|(_, word)| word.state == State::Standing && !word.forms.is_empty())
        .filter(|(at, _)| !stands.iter().any(|(_, stand)| stand.word == *at))
        .map(|(_, word)| format!("  row {}: {}", word.row, word.name))
        .collect()
}

/// Each keep row that kept no form, as a failure says it. `kept` holds how
/// many forms each keep row of the list kept.
fn idle_keeps(list: &List<'_>, kept: &[usize]) -> Vec<String> {
    let rows = list.kept.iter().zip(kept);
    rows.filter(|(_, forms)| **forms == 0)
        .map(|(keep, _)| format!("  row {}: {}: {}", keep.row, keep.path, keep.text))
        .collect()
}

/// The rows of `text` that hold a form of `list`: each form as the list writes
/// it, with its row.
fn found<'a>(list: &'a List<'a>, text: &str) -> Vec<(&'a str, usize)> {
    Finder::of(list)
        .stands(text.as_bytes())
        .into_iter()
        .map(|stand| (list.words[stand.word].forms[stand.form].written, stand.row))
        .collect()
}

#[test]
fn the_list_reads_and_allows_itself() {
    assert!(!LISTED.words.is_empty(), "{LIST_PATH} names no word");
    // The list holds every form. Were it read, each word would stand in it for
    // good, and no `standing` word could ever be found gone.
    assert!(
        LISTED.allowed.contains(&LIST_PATH),
        "{LIST_PATH} does not allow itself"
    );
}

#[test]
fn the_reader_refuses_a_row_that_it_does_not_understand() {
    let no_row = format!("row 1: {NO_ROW}");
    let no_form = format!("row 2: {NO_ROW}");
    for (list, refusal) in [
        ("    old-key\n", "row 1: a form stands before any word"),
        (
            "gone | `old-key` | `new-key`\n",
            "row 1: a state is `standing` or `retired`, not `gone`",
        ),
        ("retired | `old-key`\n", no_row.as_str()),
        ("retired | `old-key` | `new-key`\n  old-key\n", no_form.as_str()),
        (
            "retired | `old-key` | `new-key`\n    o ld-key\n",
            "row 2: the form `o ld-key` does not start with two plain bytes: no space, no `[]`, no `\\w`, no `\\*`",
        ),
        (
            "retired | `old-key` | `new-key`\n    o\n",
            "row 2: the form `o` does not start with two plain bytes: no space, no `[]`, no `\\w`, no `\\*`",
        ),
        (
            "retired | `old-key` | `new-key`\n    [].old-key\n",
            "row 2: the form `[].old-key` does not start with two plain bytes: no space, no `[]`, no `\\w`, no `\\*`",
        ),
        (
            "retired | `old-key` | `new-key`\n    o\\wld-key\n",
            "row 2: the form `o\\wld-key` does not start with two plain bytes: no space, no `[]`, no `\\w`, no `\\*`",
        ),
        (
            "retired | `old-key` | `new-key`\n    o\\*ld-key\n",
            "row 2: the form `o\\*ld-key` does not start with two plain bytes: no space, no `[]`, no `\\w`, no `\\*`",
        ),
        (
            "    keep | docs/page.md | a text | a keep row with no word above it\n",
            "row 1: a keep row stands before any word",
        ),
        (
            "retired | `old-key` | `new-key`\n    keep | docs/page.md |   | the text is blank\n",
            "row 2: a keep row names the text that stays",
        ),
        (
            "keep | docs/page.md | a text | a keep row that stands under no word\n",
            no_row.as_str(),
        ),
        (
            "retired | `old-key` | `new-key`\n    old-key | crates/one\n",
            "row 2: the folder of the form `old-key` does not end with `/`",
        ),
        (
            "retired | `old-key` | `new-key`\n    old-key\nstanding | `older-key` | `new-key`\n    \\bold-key\n",
            "row 4: the form `\\bold-key` stands twice",
        ),
    ] {
        assert_eq!(List::read(list).err().as_deref(), Some(refusal), "{list}");
    }
}

#[test]
fn a_form_stands_in_each_row_that_holds_it() {
    let list = List::read("retired | `old-key` | `new-key`\n    old-key\n    \"old\": \"x\"\n")
        .expect("a list");
    let text = [
        "first: 1",
        "an old-key here, and old-key again",
        "{\"old\":\"x\"}",
        "{\"old\":  \t\"x\"}",
        "{\"old\" : \"x\"}",
        "old-",
        "key",
        "the text ends in old-key",
    ]
    .join("\n");
    let spaced = "\"old\": \"x\"";
    assert_eq!(
        found(&list, &text),
        [("old-key", 2), (spaced, 3), (spaced, 4), ("old-key", 8)],
        "once a row; a space of the form is no space or several; no form runs over two rows"
    );
}

#[test]
fn a_brace_stands_for_that_brace_written_once_or_twice() {
    let list = List::read("retired | `old` | `new`\n    old: { key: 1 }\n").expect("a list");
    let text = [
        "old: { key: 1 }",
        // A `format!` text writes each brace twice.
        "old: {{ key: 1 }}",
        "old:{{key: 1}}",
        "old: {{{ key: 1 }}}",
        "old: {{ key: 1",
    ]
    .join("\n");
    let form = "old: { key: 1 }";
    assert_eq!(
        found(&list, &text),
        [(form, 1), (form, 2), (form, 3)],
        "once or twice, and no more"
    );
}

#[test]
fn an_edge_mark_asks_for_the_edge_of_a_word() {
    let list = List::read("retired | `by` | nothing\n    \\bby: old\\b\n").expect("a list");
    let text = [
        "by: old",
        "standby: old",
        "by: older",
        "(by: old)",
        "  by:old,",
        "by: old_",
        "by: old",
    ]
    .join("\n");
    let form = "\\bby: old\\b";
    assert_eq!(
        found(&list, &text),
        [(form, 1), (form, 4), (form, 5), (form, 7)],
        "a letter, a digit or an underscore at either end is another word"
    );
}

#[test]
fn an_index_mark_stands_for_an_index_of_any_text() {
    let list = List::read("retired | `old` | `new`\n    rules[].old\\b\n").expect("a list");
    let text = [
        "rules[].old",
        "rules[0].old",
        "rules[N].old",
        "rules[{at}].old = 1",
        "rules.old",
        "rules[0], more[1].old",
        "rules[0",
        "].old",
        "rules[0].older",
    ]
    .join("\n");
    let form = "rules[].old\\b";
    assert_eq!(
        found(&list, &text),
        [(form, 1), (form, 2), (form, 3), (form, 4)],
        "an index closes in its row, and the form goes on right behind it"
    );
}

#[test]
fn a_letter_mark_asks_for_a_name_and_no_block() {
    let list = List::read("retired | `old` | `new`\n    \\bold: { key: \\w\n").expect("a list");
    let text = [
        "old: { key: name, more: other }",
        "old: { key: 7 }",
        "old: { key: { pick: random } }",
        "old: { key: \"name\" }",
        "old: { key:",
    ]
    .join("\n");
    let form = "\\bold: { key: \\w";
    assert_eq!(
        found(&list, &text),
        [(form, 1), (form, 2)],
        "a letter, a digit or an underscore stands at the mark"
    );
}

#[test]
fn a_run_mark_stands_for_any_text_of_the_row() {
    let list = List::read("retired | `old` | `new`\n    rule: {\\*old:\n").expect("a list");
    let text = [
        "rule: { old: 1 }",
        "rule: {old: 1}",
        "rule: { other: \"a\", deep: { more: 1 }, old: 2 }",
        // A `format!` text writes each brace twice.
        "rule: {{ put: {value}, old: 2 }}",
        // The mark reads no structure: it finds the key behind the map's end
        // and inside a string too. A keep row names such a row that stays.
        "{ rule: { other: 1 }, old: 2 }",
        "rule: { name: \"a, old: 1\" }",
        "rule: { other: 1,",
        "  old: 2 }",
        "rule: { older: 1 }",
        "old: 1, rule: { other: 2 }",
    ]
    .join("\n");
    let form = "rule: {\\*old:";
    assert_eq!(
        found(&list, &text),
        [
            (form, 1),
            (form, 2),
            (form, 3),
            (form, 4),
            (form, 5),
            (form, 6)
        ],
        "wherever the row holds the rest behind the mark: not in another row, and not before the \
         mark"
    );
}

#[test]
fn a_keep_row_keeps_its_own_words_form_that_starts_inside_its_text() {
    let list = List::read(
        "retired | `old-key` | `new-key`\n    old-key\n    \
         keep | docs/page.md | the door's `old-key` and `other-key` | a method of that name, which stays\n    \
         keep | docs/page.md | no such text | nothing holds it\n\
         retired | `other-key` | nothing\n    other-key\n",
    )
    .expect("a list");
    let finder = Finder::of(&list);
    let text = [
        "an old-key",
        // What else the row holds is still found: another word, though it
        // starts inside the kept text, and the same word outside that text.
        "the door's `old-key` and `other-key` stay",
        "the door's `old-key` and `other-key`, and an old-key",
    ]
    .join("\n");
    let taken = |path: &str, kept: &mut [usize]| {
        let stands = finder.stands_under(path, text.as_bytes(), kept).into_iter();
        let rows = stands.map(|stand| (list.words[stand.word].name, stand.row));
        rows.collect::<Vec<_>>()
    };

    let mut kept = [0, 0];
    assert_eq!(
        taken("docs/page.md", &mut kept),
        [
            ("`old-key`", 1),
            ("`other-key`", 2),
            ("`other-key`", 3),
            ("`old-key`", 3)
        ]
    );
    assert_eq!(
        kept,
        [2, 0],
        "one form of the word kept in each of two rows"
    );
    assert_eq!(
        idle_keeps(&list, &kept),
        ["  row 4: docs/page.md: no such text"],
        "a keep row that keeps no form fails the program"
    );

    let mut elsewhere = [0, 0];
    assert_eq!(
        taken("docs/other.md", &mut elsewhere).len(),
        5,
        "a keep row holds for its own file alone"
    );
    assert_eq!(elsewhere, [0, 0]);
}

#[test]
fn a_keep_row_names_a_key_behind_a_one_row_map_that_stays() {
    // No form reads braces: on one row the key inside the map and the key
    // behind it read alike, and both are found.
    let list = List::read(
        "retired | `rule.old` | `old`, a key beside the rule\n    rule: {\\*old:\n    \
         keep | docs/page.md | { rule: { name: a }, old: 1 } | the key beside the rule, which stays\n",
    )
    .expect("a list");
    let finder = Finder::of(&list);
    let text = [
        "- { rule: { name: a, old: 1 } }",
        "- { rule: { name: a }, old: 1 }",
        "- { rule: { name: b }, old: 1 }",
    ]
    .join("\n");
    let mut kept = [0];
    let stands = finder.stands_under("docs/page.md", text.as_bytes(), &mut kept);
    let rows: Vec<usize> = stands.into_iter().map(|stand| stand.row).collect();
    assert_eq!(
        rows,
        [1, 3],
        "the key inside the map, and the key behind a map that no keep row names"
    );
    assert_eq!(kept, [1]);
}

#[test]
fn the_full_specs_page_goes_through_the_one_scan_with_its_keep_rows() {
    let list = format!(
        "allow | {FULL_SPEC} | the page names each word in its section of changes\n\
         retired | `old-key` | `new-key`\n    old-key\n    \
         keep | {FULL_SPEC} | the door's `old-key` | a method of that name, which stays\n"
    );
    let list = List::read(&list).expect("a list");
    let finder = Finder::of(&list);
    let page = [
        "# Page",
        "the door's `old-key` stays",
        CHANGES,
        "old-key left the spec",
        "## After",
        "an old-key here",
    ]
    .join("\n");
    let mut held = Held::of(&list);
    held.take(&finder, FULL_SPEC, page.as_bytes());
    let rows: Vec<usize> = held.stays.iter().map(|stand| stand.row).collect();
    assert_eq!(
        rows,
        [6],
        "the section of changes is not read, and the kept text is passed over"
    );
    assert_eq!(
        held.kept,
        [1],
        "the keep row is counted, so it is not found idle"
    );
    assert!(held.stands.is_empty(), "the page's rows are held apart");
}

#[test]
fn a_backslash_that_starts_no_mark_is_plain_text() {
    // A key as a string of Rust source escapes it: `\"old\":`.
    let list = List::read("retired | `old` | `new`\n    \\\"old\\\":\n")
        .expect("a form may start with a backslash");
    let text = "let spec = \"{\\\"old\\\":1}\";\n{\"old\":1}";
    assert_eq!(found(&list, text), [("\\\"old\\\":", 1)]);
}

#[test]
fn a_form_held_to_a_folder_stands_under_that_folder_alone() {
    let list =
        List::read("retired | `Old` | `New`\n    \\bOld\\b | crates/one/\n").expect("a list");
    let finder = Finder::of(&list);
    // The list keeps nothing.
    let rows = |path: &str| finder.stands_under(path, b"use that::Old;", &mut []).len();
    assert_eq!(rows("crates/one/src/lib.rs"), 1);
    assert_eq!(rows("crates/other/src/lib.rs"), 0);
    assert_eq!(
        rows("more/crates/one/src/lib.rs"),
        0,
        "a folder is read from the root"
    );
}

/// A page of the crate, for a row that reads the same in every file.
const PAGE: &str = "crates/grand_central/docs/policy-spec.md";

/// Rows of the layout that the words leave, each with its file and with the
/// start of the name of the word that the list finds in it.
const LEFT: &[(&str, &str, &str)] = &[
    (PAGE, "bindings[N].routing_key", "`routing_key`"),
    (PAGE, "bindings[0].routing_key: a header", "`routing_key`"),
    (PAGE, "bindings[N].sessions.issue_session_id", "`sessions`"),
    (
        PAGE,
        "canary: { profiles: { prefill: next-p, decode: next-d }, percent: 5 }",
        "`profiles`",
    ),
    (PAGE, "bindings[1].profiles.decode", "`profiles`"),
    (
        "crates/grand_central/docs/design-decisions.md",
        "A `pd-pair` binding names its canary's profiles by side (`canary.profiles`), as it names its own,",
        "`profiles`",
    ),
    (
        "crates/grand_central/docs/design-document.md",
        "    profiles: { prefill: prefill, decode: decode }",
        "`profiles`",
    ),
    (PAGE, "bindings[0].overload.enabled", "`overload`"),
    (PAGE, "admissions.batch.load_limits[2].pool", "`pool`"),
    (PAGE, "load_limits[N].used", "`used`"),
    (PAGE, "load_limits[0].headroom", "`headroom`"),
    (PAGE, "load_limits[].reopen", "`reopen`"),
    (PAGE, "rate_limits[1].by", "`by`"),
    (PAGE, "rate_limits[0].mode", "`mode`"),
    (
        "crates/grand_central/src/document/mod.rs",
        "    AcrossRanks, Admission, AdmissionLoadLimit, AdmissionMode, AdmissionQueue,",
        "`mode`",
    ),
    (
        "model_gateway/src/config/policy_document.rs",
        "AdmissionMode::CountOnly => {}",
        "`mode`",
    ),
    (PAGE, "scheduler.queues[0].priority.min", "`priority`"),
    (
        "crates/grand_central/src/stages/filters.rs",
        "impl Filter for HasRoom {",
        "`has-room`",
    ),
    (
        "crates/grand_central/src/document/spec/stages.rs",
        "pub struct HasRoomParams {",
        "`has-room`",
    ),
    (
        "model_gateway/src/app_context.rs",
        "// The shed word in force: a supplied document's own",
        "`overload`",
    ),
    (
        "crates/grand_central/docs/rate-limit.md",
        "A limit under count-only refuses nothing.",
        "`mode`",
    ),
    (
        "crates/grand_central/docs/admission.md",
        "## Count-only",
        "`mode`",
    ),
    (
        "crates/grand_central/docs/admission.md",
        "A limit under `enforce` with no room sheds it under `admission-limit` instead.",
        "`mode`",
    ),
    (
        "crates/grand_central/benches/in_process/admitted.rs",
        "&[r#\"\"pool\":\"prefill\",\"#, r#\"\"pool\":\"decode\",\"#]",
        "`pool`",
    ),
    (
        PAGE,
        "  - match: { model: \"*\", phase: [encode, prefill, decode] }",
        "`match.phase`",
    ),
    (
        "crates/grand_central/benches/decision.rs",
        "{ \"match\": { \"model\": \"pd/*\", \"phase\": [\"prefill\", \"decode\"] }, \"plan\": \"pd-pair\" },",
        "`match.phase`",
    ),
    (
        "crates/grand_central/REFERENCE.md",
        "- A worker's number counted among only the workers that a binding's labels keep (`match.labels`).",
        "`match.labels`",
    ),
    (
        PAGE,
        "  - match: { model: \"chat-*\", labels: [tier=gold] }",
        "`match.labels`",
    ),
    (
        "crates/grand_central/tests/unit/engine/framework/binding_labels/tests.rs",
        "{\"match\":{\"model\":\"zoned-*\",\"labels\":[\"zone\"]},\"profile\":\"turns\"},",
        "`match.labels`",
    ),
    (
        "model_gateway/src/config/policy_document.rs",
        "\"bindings\":[{\"match\":{\"model\":\"*\",\"prompt_tokens\":{\"min\":8},\"labels\":[\"tier=gold\"]},",
        "`match.labels`",
    ),
    (
        "crates/grand_central/docs/spec-field-reference.md",
        "### `admissions.<name>.load_limits[]`",
        "`load_limits`",
    ),
    (
        PAGE,
        "| `headroom` | The share of the capacity kept free, from 0 to under 1. | `0` |",
        "`headroom`",
    ),
    (
        "model_gateway/tests/unit/config/policy_document/shadows.rs",
        "\"bindings\":[{{\"match\":{{\"model\":\"*\",\"phase\":{phases}}},",
        "`match.phase`",
    ),
    (
        "crates/grand_central/tests/unit/document/operator/audit/tests.rs",
        "bindings:\\n  - match: { model: \\\"*\\\", phase: [prefill, decode] }\\n    plan: pd-pair\\n",
        "`match.phase`",
    ),
    (
        "crates/grand_central/tests/document/has_room_rule.rs",
        "\"filter\":[{{\"has-room\":{{\"used\":{{\"sent.tokens\":1}},\"capacity_per_worker\":500}}}}],",
        "`used`",
    ),
    (
        "crates/grand_central/tests/document/signal_terms.rs",
        "    profiles: {{ prefill: side, decode: side }}",
        "`profiles`",
    ),
    (
        "crates/grand_central/tests/unit/document/applied/tests.rs",
        "format!(r#\",\"overload\":{{\"enabled\":{enabled}}}\"#)",
        "`overload`",
    ),
];

/// Rows of the layout that stays, and rows of code that only look like a
/// word, each with its file: the list finds no word in any.
const KEPT: &[(&str, &str)] = &[
    (PAGE, "view.routing_key"),
    (PAGE, "bindings[0].sessions"),
    (
        "model_gateway/src/config/policy_document.rs",
        "spec.bindings[0].sessions.as_deref()",
    ),
    (PAGE, "sessions.by-user.issue_session_id"),
    (PAGE, "\"profile\": {\"prefill\": \"a\", \"decode\": \"b\"}"),
    (
        PAGE,
        "canary: { profile: { prefill: next-p, decode: next-d }, percent: 5 }",
    ),
    (PAGE, "profiles: { encode: { pick: round-robin } }"),
    (PAGE, "bindings[1].profile.decode"),
    (
        "crates/grand_central/tests/unit/engine/in_process/by_canary/tests.rs",
        "    with_canary.profiles.insert(\"next\".into(), next.clone());",
    ),
    (PAGE, "load_limits.prefill[].headroom_percent"),
    (PAGE, "load_limits.decode[0].reopen_at_percent"),
    (PAGE, "load_limits.prefill[0].limit"),
    (
        "crates/grand_central/src/document/spec/validate/admission.rs",
        "let first = &load_limits[0].headroom_percent;",
    ),
    (PAGE, "\"headroom_percent\": 5, \"reopen_at_percent\": 90"),
    (
        PAGE,
        "`headroom_percent`, `reopen_at_percent` and `limit_percent`",
    ),
    (
        PAGE,
        "\"limit\": 2000, \"metrics\": [{ \"name\": \"load.queued\", \"multiplier\": 1 }]",
    ),
    (PAGE, "rate_limits[0].tenants"),
    (PAGE, "scheduler.queues[0].priority"),
    (PAGE, "\"match\": { \"priority\": { \"min\": 10 } }"),
    (PAGE, "match: { priority: { max: 5 } }"),
    (PAGE, "has-capacity: { refuse_when_all_overloaded: true }"),
    (PAGE, "labels: { pool: batch }"),
    (
        "model_gateway/src/middleware/scheduler/state.rs",
        "pub enum AdmissionMode {",
    ),
    (
        "model_gateway/src/server.rs",
        "middleware::scheduler::AdmissionMode::Legacy => (None, None),",
    ),
    (
        "grpc_servicer/smg_grpc_servicer/sglang/epd_plugin.py",
        "scheduler.model_config",
    ),
    (
        "crates/grand_central/src/stages/filters.rs",
        "pub(crate) struct HasRoomRule {",
    ),
    (
        "crates/tokenizer/src/wordpiece.rs",
        "//! run of characters; a finished word is matched greedily, longest piece",
    ),
    (
        "model_gateway/src/policies/cache_aware.rs",
        "/// the registry (then the policy stays count-only).",
    ),
    (
        "crates/grand_central/tests/classic/sheets/bucket.json",
        "      \"pool\": \"prefill\",",
    ),
    (
        "crates/grand_central/docs/service.md",
        "  `headroom` is 0 where no report states an admission window.",
    ),
    (
        PAGE,
        "{ \"match\": { \"model\": \"labels\" }, \"profile\": \"p\" }",
    ),
    // A text that a keep row of the list names.
    (
        "crates/grand_central/src/document/operator/document_manager.rs",
        "    /// host asks before it offers an [`enforce`](Self::enforce) or a",
    ),
];

#[test]
fn the_list_finds_its_words_in_the_layout_they_leave_and_none_in_what_stays() {
    let finder = Finder::of(&LISTED);
    // A row that stays may hold a text that the list keeps.
    let mut kept = vec![0; LISTED.kept.len()];
    let mut words = |path: &str, row: &str| -> Vec<&str> {
        let stands = finder.stands_under(path, row.as_bytes(), &mut kept);
        let names = stands
            .into_iter()
            .map(|stand| LISTED.words[stand.word].name);
        names.collect()
    };
    for (path, row, word) in LEFT {
        let found = words(path, row);
        assert!(
            found.iter().any(|name| name.starts_with(word)),
            "{path}: {row}: the list finds {found:?}, not {word}"
        );
    }
    for (path, row) in KEPT {
        assert_eq!(words(path, row), [""; 0], "{path}: {row}");
    }
}

/// The page of the full spec, by its path from the repository's root. The list
/// allows it for its section of changes.
const FULL_SPEC: &str = "crates/grand_central/docs/full-spec.md";

/// The heading of the full spec's page under which it names what changed
/// against main. That section alone names the words that leave: the rest of
/// the page is the layout that stays.
const CHANGES: &str = "## What changed against the spec on main";

/// A page with the rows of one section blanked: from the row that is
/// `heading` to the next heading of the second level. Every other row keeps
/// its number, whether a row ends with a line feed alone or not.
fn without_section(page: &str, heading: &str) -> String {
    let mut inside = false;
    let rows = page.lines().map(|row| {
        if row.starts_with("## ") {
            inside = row.trim_end() == heading;
        }
        if inside {
            ""
        } else {
            row
        }
    });
    rows.collect::<Vec<&str>>().join("\n")
}

#[test]
fn a_section_is_left_out_up_to_the_next_heading_of_its_level() {
    let rows = [
        "# Page",
        "kept",
        "## Changes",
        "old-key",
        "### Deeper",
        "old-key",
        "## After",
        "kept too",
    ];
    for end in ["\n", "\r\n"] {
        assert_eq!(
            without_section(&rows.join(end), "## Changes"),
            "# Page\nkept\n\n\n\n\n## After\nkept too",
            "rows that end with {end:?}"
        );
    }
}

#[test]
fn the_list_finds_no_word_in_the_full_spec_that_stays() {
    // The repository's read took the page without its section of changes,
    // with the list's keep rows.
    assert!(
        LISTED.allowed.contains(&FULL_SPEC) && HELD.paths.iter().any(|path| path == FULL_SPEC),
        "{LIST_PATH} allows {FULL_SPEC}, and the repository holds it"
    );
    let stands = HELD.stays.iter();
    let found: Vec<String> = stands
        .map(|stand| {
            let word = &LISTED.words[stand.word];
            let (row, form) = (stand.row, word.forms[stand.form].written);
            format!("  row {row}: {}, found as `{form}`", word.name)
        })
        .collect();
    assert!(
        found.is_empty(),
        "a form of {LIST_PATH} finds a word in the spec that stays ({FULL_SPEC}). A text that stays \
         takes a keep row:\n{}",
        found.join("\n")
    );
}

#[test]
fn a_retired_word_fails_at_its_row_and_a_standing_word_once_it_is_gone() {
    let list = List::read(
        "retired | `old-key` | `new-key`\n    old-key\nstanding | `older-key` | nothing\n    older-key\n",
    )
    .expect("a list");
    let finder = Finder::of(&list);
    let held = |text: &str| -> Vec<(String, Stand)> {
        let stands = finder.stands(text.as_bytes()).into_iter();
        stands
            .map(|stand| ("docs/page.md".to_owned(), stand))
            .collect()
    };

    let both = held("a page\nwith an old-key\nand an older-key\n");
    assert_eq!(
        retired_rows(&list, &both),
        ["  docs/page.md:2: `old-key`, found as `old-key`. A spec now writes: `new-key`"]
    );
    assert!(gone(&list, &both).is_empty(), "the standing word stands");

    let neither = held("a page with no word\n");
    assert!(
        retired_rows(&list, &neither).is_empty(),
        "no row, no failure"
    );
    assert_eq!(gone(&list, &neither), ["  row 3: `older-key`"]);
}

#[test]
fn a_path_that_git_lists_once_for_each_stage_is_held_once() {
    // A merge that stopped on `a` lists it three times.
    assert_eq!(paths("b\0a\0a\0a\0c\0"), ["a", "b", "c"]);
}

#[test]
fn what_is_no_file_is_passed_over_and_a_failed_lookup_is_not() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = folder.join("Cargo.toml");
    assert!(is_a_file(&file).expect("a file"));
    assert!(!is_a_file(folder).expect("a folder"));
    assert!(!is_a_file(&folder.join("no-such-file")).expect("a file that is gone"));
    assert!(
        !is_a_file(&file.join("under")).expect("a file where a folder stood"),
        "what stood under a folder that is a file now is gone too"
    );
    // No name holds a NUL byte, so this lookup fails, and not as the lookup
    // of a file that is gone does.
    is_a_file(&folder.join("no\0name")).expect_err("a failed lookup is handed on");
}

#[test]
fn no_file_holds_a_retired_word() {
    let rows = retired_rows(&LISTED, &HELD.stands);
    assert!(
        rows.is_empty(),
        "these rows hold a word that the policy spec retired ({LIST_PATH} lists each, and a text that \
         stays takes a keep row there):\n{}",
        rows.join("\n")
    );
}

#[test]
fn a_standing_word_still_stands_in_some_file() {
    let gone = gone(&LISTED, &HELD.stands);
    assert!(
        gone.is_empty(),
        "no file holds these words any more. Mark each `retired` in {LIST_PATH}, so that it cannot \
         come back unseen:\n{}",
        gone.join("\n")
    );
}

#[test]
fn the_repository_holds_each_file_and_folder_that_the_list_names() {
    let files = LISTED.allowed.iter().copied();
    let missing: Vec<&str> = files
        .filter(|path| !HELD.paths.iter().any(|held| held == path))
        .collect();
    assert!(
        missing.is_empty(),
        "{LIST_PATH} allows files that the repository does not hold: {missing:?}"
    );
    let forms = LISTED.words.iter().flat_map(|word| &word.forms);
    let empty: Vec<&str> = forms
        .filter_map(|form| form.under)
        .filter(|folder| !HELD.paths.iter().any(|held| held.starts_with(folder)))
        .collect();
    assert!(
        empty.is_empty(),
        "{LIST_PATH} holds a form to folders that the repository does not hold: {empty:?}"
    );
}

#[test]
fn each_keep_row_keeps_a_row_that_a_form_finds() {
    let idle = idle_keeps(&LISTED, &HELD.kept);
    assert!(
        idle.is_empty(),
        "no form starts inside the text of these keep rows of {LIST_PATH}. Take each out, or write \
         its text as the row holds it now:\n{}",
        idle.join("\n")
    );
}

#[test]
#[ignore = "the work list of a change that retires a word: run by name with --nocapture"]
fn where_each_word_stands() {
    let mut out = io::stdout().lock();
    for (at, word) in LISTED.words.iter().enumerate() {
        let stands = HELD.stands.iter().filter(|(_, stand)| stand.word == at);
        let stands: Vec<&(String, Stand)> = stands.collect();
        let mut rows: Vec<(&str, usize)> = stands
            .iter()
            .map(|(path, stand)| (path.as_str(), stand.row))
            .collect();
        rows.dedup();
        let mut files: Vec<&str> = rows.iter().map(|(path, _)| *path).collect();
        files.dedup();
        let (state, name) = (word.state.written(), word.name);
        writeln!(
            out,
            "{state} {name}: {} rows in {} files",
            rows.len(),
            files.len()
        )
        .expect("stdout");
        for (path, stand) in stands {
            let (row, form) = (stand.row, word.forms[stand.form].written);
            writeln!(out, "  {path}:{row}: {form}").expect("stdout");
        }
    }
    writeln!(out, "{} files read", HELD.files).expect("stdout");
}
