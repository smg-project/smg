//! The benchmarks page's tables, read against the manifest and the gate
//! files. A row of a table of targets names its target by the first code
//! span of its first cell, and each later code span of that cell is a Cargo
//! feature. Every `[[bench]]` entry the walk reads has one row, in a table
//! under the heading that names its file's folder with its closing slash,
//! with the features the entry requires. A row of the gates' table links a
//! gate file by its name, names a bench target whose file's path stands
//! quoted in that gate file, and states the least and greatest threshold
//! the walk reads there; every gate file whose text holds a path under
//! this crate's `benches/` has one row. Each command of the page names a
//! bench target ahead of its `--`, with the features the target requires
//! by name.
//!
//! The walks are no TOML reader and no Markdown reader. They read the
//! spellings the manifest, the gate files and the page hold today: a
//! `[[bench]]` head alone on its line, values in double quotes, a
//! `threshold = 0.NN` line at its line's start, a row that opens with a
//! bar. A file that spells one of them another way can pass or fail where
//! a full reader would not.

use std::{fs, io, path::Path};

use crate::{benchmarks, command_faults, commands, fence, spans};

/// The heading row of each of the page's tables of targets.
const TARGETS: &str = "| Target | What it times |";

/// The heading row of the page's table of gates.
const GATES: &str = "| Gate | Bench target | Rows it holds | Threshold by row |";

/// The commands the page shows: the case counts them.
const COMMANDS: usize = 4;

/// The folder of the repository's gate files, from the crate's folder.
const GATE_FOLDER: &str = "../../.github/bench-gates";

/// How the gate files spell the folder of this crate's bench sources.
const SOURCES: &str = "crates/grand_central/benches/";

/// A `[[bench]]` entry of a manifest: its name, its file's path, the
/// features it requires and its own lines.
struct Entry<'a> {
    name: &'a str,
    path: String,
    features: Vec<&'a str>,
    text: &'a str,
}

/// The words in double quotes behind the `=` of the first line of `entry`
/// that sets `key`: none where no line sets it, or where that line holds
/// none.
fn quoted<'a>(entry: &'a str, key: &str) -> Vec<&'a str> {
    entry
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(name, _)| name.trim() == key)
        .into_iter()
        .flat_map(|(_, value)| value.split('"').skip(1).step_by(2))
        .collect()
}

/// The `[[bench]]` entries of a manifest's text, by the spelling this
/// crate's manifest holds: the head alone on its line, the name in double
/// quotes. An entry ends where a line that opens with `[` follows. One
/// whose `path` the walk does not read stands at Cargo's own place for it,
/// `benches/<name>.rs`.
fn entries(manifest: &str) -> Vec<Entry<'_>> {
    manifest
        .split("\n[[bench]]\n")
        .skip(1)
        .filter_map(|behind| {
            let text = behind.split("\n[").next().unwrap_or_default();
            let name = quoted(text, "name").first().copied()?;
            let path = quoted(text, "path")
                .first()
                .map_or_else(|| format!("benches/{name}.rs"), |path| (*path).to_owned());
            Some(Entry {
                name,
                path,
                features: quoted(text, "required-features"),
                text,
            })
        })
        .collect()
}

/// What the walk of a manifest reports as unread: more lines that open
/// with `[[bench]]` than entries read (text behind a head on its line, a
/// name in other quotes), and a `required-features` line that holds no
/// `]`, whose list ends on a later line.
fn unread(manifest: &str, entries: &[Entry<'_>]) -> Vec<String> {
    let mut faults = Vec::new();
    let heads = manifest
        .lines()
        .filter(|line| line.trim_start().starts_with("[[bench]]"))
        .count();
    if heads != entries.len() {
        faults.push(format!(
            "the manifest holds {heads} `[[bench]]` heads, and the walk reads {} entries",
            entries.len()
        ));
    }
    for entry in entries {
        let open = entry.text.lines().any(|line| {
            line.split_once('=').is_some_and(|(key, value)| {
                key.trim() == "required-features" && !value.contains(']')
            })
        });
        if open {
            faults.push(format!(
                "`{}`: its required features do not end on their line, and the walk reads one line",
                entry.name
            ));
        }
    }
    faults
}

/// A row of the page's tables of targets: the folder its table stands
/// under, its target and the features it names.
struct Row<'a> {
    folder: &'a str,
    target: &'a str,
    features: Vec<&'a str>,
}

/// Whether a table's line is a ruled line: bars, dashes, colons and
/// spaces alone, a dash among them. Its cells are not counted.
fn ruled(line: &str) -> bool {
    line.contains('-') && line.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// The rows of every table of `page` under the heading row `TARGETS`, and
/// what is wrong with those tables' form. A table's folder is the first
/// code span of the last heading above it, and a heading with no code span
/// names none. A table's lines are those that open with a bar behind its
/// heading row, up to the first line that does not. The first of them is
/// the table's ruled line: where it is none, that is a fault, and the line
/// is read as a row. A row with no code span in its first cell is a fault
/// too: it shows a target the walk cannot read. A heading row with no such
/// line behind it has no row and no fault.
fn rows(page: &str) -> (Vec<Row<'_>>, Vec<String>) {
    let (mut rows, mut faults) = (Vec::new(), Vec::new());
    let (mut folder, mut fenced) = ("", false);
    // The lines of a table read so far: none outside a table.
    let mut inside: Option<usize> = None;
    for line in page.lines() {
        if fence(line).is_some() {
            fenced = !fenced;
        }
        if fenced {
            continue;
        }
        if line.starts_with('#') {
            folder = line.split('`').nth(1).unwrap_or_default();
        }
        if line.starts_with(TARGETS) {
            inside = Some(0);
            continue;
        }
        let Some(read) = inside.filter(|_| line.starts_with('|')) else {
            inside = None;
            continue;
        };
        inside = Some(read + 1);
        if read == 0 {
            if ruled(line) {
                continue;
            }
            faults.push(format!(
                "a table of targets has no ruled line under its heading row: `{line}`"
            ));
        }
        let mut named = spans(line, 1);
        match named.next() {
            Some(target) => rows.push(Row {
                folder,
                target,
                features: named.collect(),
            }),
            None => faults.push(format!(
                "a row of a table of targets names no target: `{line}`"
            )),
        }
    }
    (rows, faults)
}

/// What is wrong with the page's rows against the manifest's entries: a
/// target that stands in two rows, one that is no entry, a row whose
/// features are not the entry's in any order, a row whose folder is not
/// its entry's file's folder with a closing slash, or an entry no row
/// names.
fn faults(rows: &[Row<'_>], entries: &[Entry<'_>]) -> Vec<String> {
    let mut faults = Vec::new();
    for (at, row) in rows.iter().enumerate() {
        let target = row.target;
        if rows.iter().take(at).any(|earlier| earlier.target == target) {
            faults.push(format!("`{target}` stands in two rows"));
        }
        let Some(entry) = entries.iter().find(|entry| entry.name == target) else {
            faults.push(format!("`{target}` is no bench target of the manifest"));
            continue;
        };
        let (mut required, mut named) = (entry.features.clone(), row.features.clone());
        required.sort_unstable();
        named.sort_unstable();
        if required != named {
            faults.push(format!(
                "`{target}`: the row names the features {:?}, and the manifest requires {:?}",
                row.features, entry.features
            ));
        }
        let folder = entry.path.rsplit_once('/').map_or("", |(folder, _)| folder);
        if row.folder.strip_suffix('/') != Some(folder) {
            faults.push(format!(
                "`{target}` stands under `{}`, and its file is `{}`",
                row.folder, entry.path
            ));
        }
    }
    for entry in entries {
        if !rows.iter().any(|row| row.target == entry.name) {
            faults.push(format!("no row names the bench target `{}`", entry.name));
        }
    }
    faults
}

/// A gate file of the repository: its name in the folder and its text.
struct GateFile {
    name: String,
    text: String,
}

/// The least and the greatest value among the lines of a gate file's text
/// that open with `threshold` and an `=`, as the page writes them, in whole
/// percents: `10–15%`, or `10%` where they are one. The walk reads a value
/// written as `0.` and up to two digits: `0.4` is forty percent. None
/// where no such line stands, or where one's value is written otherwise
/// (`0.125`, `0.100`, `1.5`).
fn thresholds(text: &str) -> Option<String> {
    let mut percents = Vec::new();
    for line in text.lines() {
        let Some(value) = line.strip_prefix("threshold") else {
            continue;
        };
        // A key that begins with the word sets no threshold.
        let Some(value) = value.trim_start().strip_prefix('=') else {
            continue;
        };
        let hundredths = value.trim().strip_prefix("0.")?;
        // Two digits of hundredths: `0.4` is forty percent.
        let digits = format!("{hundredths:0<2}");
        if digits.len() != 2 {
            return None;
        }
        percents.push(digits.parse::<u32>().ok()?);
    }
    let (least, most) = (percents.iter().min()?, percents.iter().max()?);
    Some(if least == most {
        format!("{least}%")
    } else {
        format!("{least}\u{2013}{most}%")
    })
}

/// What is wrong with the page's table of gates against the manifest's
/// entries and the gate files: a row whose link ends in no gate file's
/// name, or in one another row's link ends in; a row whose target is no
/// entry, or an entry whose file's path does not stand quoted in the gate
/// file's text; a row whose fourth cell is not the file's thresholds; or a
/// gate file whose text holds a path under this crate's `benches/` and
/// that no row names. The table's rows are the lines that open with a bar
/// behind its heading row, a ruled line left out. A fence around them is
/// not seen.
fn gate_faults(page: &str, entries: &[Entry<'_>], files: &[GateFile]) -> Vec<String> {
    let mut faults = Vec::new();
    let mut linked: Vec<&str> = Vec::new();
    let rows = page
        .lines()
        .skip_while(|line| !line.starts_with(GATES))
        .skip(1)
        .take_while(|line| line.starts_with('|'))
        .filter(|line| !ruled(line));
    for row in rows {
        // A row's first bar opens it, so its cells stand from 1.
        let cells: Vec<&str> = row.split('|').map(str::trim).collect();
        let name = cells
            .get(1)
            .and_then(|cell| cell.split_once("]("))
            .and_then(|(_, target)| target.split(')').next())
            .and_then(|target| target.rsplit('/').next())
            .unwrap_or_default();
        let Some(file) = files.iter().find(|file| file.name == name) else {
            faults.push(format!(
                "a gate's row links no gate file of the folder: `{row}`"
            ));
            continue;
        };
        if linked.contains(&name) {
            faults.push(format!("two rows link the gate file `{name}`"));
        }
        linked.push(name);
        let target = spans(row, 2).next().unwrap_or_default();
        match entries.iter().find(|entry| entry.name == target) {
            None => faults.push(format!(
                "the row of `{name}` names `{target}`, which is no bench target of the manifest"
            )),
            Some(entry) => {
                let source = format!("\"crates/grand_central/{}\"", entry.path);
                if !file.text.contains(&source) {
                    faults.push(format!(
                        "the row of `{name}` names `{target}`, and the gate file lists no source {source}"
                    ));
                }
            }
        }
        let stated = cells.get(4).copied().unwrap_or_default();
        let held = thresholds(&file.text);
        if held.as_deref() != Some(stated) {
            faults.push(format!(
                "the row of `{name}` states the thresholds `{stated}`, and the gate file holds {held:?}"
            ));
        }
    }
    for file in files {
        if file.text.contains(SOURCES) && !linked.contains(&file.name.as_str()) {
            faults.push(format!("no row links the gate file `{}`", file.name));
        }
    }
    faults
}

/// What is wrong with a command of the page: what the root's reading of a
/// cargo command finds over the whole line, then, among the words ahead of
/// `--`: no `--bench` word with a value behind it, a first one whose value
/// names no entry, or a feature the entry requires that the value of the
/// first `--features` word does not name. Cargo reads the words ahead of
/// `--` and the bench program the rest. A flag and its value are two
/// words here, and a feature that turns the required one on is not
/// followed.
fn bench_faults(command: &str, entries: &[Entry<'_>]) -> Vec<String> {
    let mut faults = command_faults(command);
    let words: Vec<&str> = command
        .split_whitespace()
        .take_while(|word| *word != "--")
        .collect();
    let behind = |flag: &str| {
        let at = words.iter().position(|word| *word == flag)?;
        words.get(at + 1).copied()
    };
    let Some(target) = behind("--bench") else {
        faults.push(format!("`{command}`: it names no bench target"));
        return faults;
    };
    let Some(entry) = entries.iter().find(|entry| entry.name == target) else {
        faults.push(format!(
            "`{command}`: the manifest declares no bench target {target}"
        ));
        return faults;
    };
    let given: Vec<&str> = behind("--features")
        .into_iter()
        .flat_map(|list| list.split(','))
        .collect();
    for feature in &entry.features {
        if !given.contains(feature) {
            faults.push(format!(
                "`{command}`: the bench target {target} requires the feature {feature}"
            ));
        }
    }
    faults
}

#[test]
fn the_benchmarks_page_names_each_bench_target_of_the_manifest() {
    let page = fs::read_to_string(benchmarks()).expect("the benchmarks page is readable");
    let manifest = include_str!("../../Cargo.toml");
    let entries = entries(manifest);
    let mut found = unread(manifest, &entries);
    let (rows, form) = rows(&page);
    found.extend(form);
    found.extend(faults(&rows, &entries));
    let commands = commands(&page);
    assert_eq!(
        commands.len(),
        COMMANDS,
        "the benchmarks page shows {COMMANDS} commands: a fence was lost, or a new command raises the count"
    );
    found.extend(
        commands
            .iter()
            .flat_map(|command| bench_faults(command, &entries)),
    );
    assert!(
        found.is_empty(),
        "the benchmarks page does not name the manifest's bench targets:\n{}",
        found.join("\n")
    );
}

#[test]
fn the_benchmarks_page_states_each_gate_as_its_gate_file_holds_it() {
    let page = fs::read_to_string(benchmarks()).expect("the benchmarks page is readable");
    let entries = entries(include_str!("../../Cargo.toml"));
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join(GATE_FOLDER);
    let files: Vec<GateFile> = fs::read_dir(&folder)
        .expect("the folder of the gate files is readable")
        .map(|file| file.expect("an entry of the folder is readable").path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "toml")
        })
        .map(|path| GateFile {
            name: path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_owned(),
            text: fs::read_to_string(&path).expect("a gate file is readable"),
        })
        .collect();
    assert!(
        files.iter().any(|file| file.text.contains(SOURCES)),
        "no gate file of {} lists a source of this crate: the walk reads another folder",
        folder.display()
    );
    let found = gate_faults(&page, &entries, &files);
    assert!(
        found.is_empty(),
        "the benchmarks page does not state the gates as their files hold them:\n{}",
        found.join("\n")
    );
}

/// The sources of `files` that stand in a folder beside a bench target's
/// file and are no target's file.
fn strays(files: &[String], entries: &[Entry<'_>]) -> Vec<String> {
    let folder = |path: &str| path.rsplit_once('/').map(|(folder, _)| folder.to_owned());
    let roots: Vec<&str> = entries.iter().map(|entry| entry.path.as_str()).collect();
    let folders: Vec<Option<String>> = roots.iter().map(|root| folder(root)).collect();
    files
        .iter()
        .filter(|file| folders.contains(&folder(file)) && !roots.contains(&file.as_str()))
        .cloned()
        .collect()
}

/// Every Rust file under `dir`, at any depth, by its path from `crate_dir`.
fn rust_files(crate_dir: &Path, dir: &Path, files: &mut Vec<String>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            rust_files(crate_dir, &path, files)?;
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            let relative = path.strip_prefix(crate_dir).map_err(io::Error::other)?;
            files.push(relative.to_string_lossy().into_owned());
        }
    }
    Ok(())
}

/// A folder of bench targets holds their files alone: a module of a target
/// stands in a folder of modules, by the manifest's note on the benches.
#[test]
fn a_folder_of_bench_targets_holds_no_module() {
    let entries = entries(include_str!("../../Cargo.toml"));
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(crate_dir, &crate_dir.join("benches"), &mut files)
        .expect("the benches are readable");
    let found = strays(&files, &entries);
    assert!(
        found.is_empty(),
        "modules in a folder of bench targets: {found:?}"
    );
}

#[test]
fn the_check_of_the_targets_holds_each_rule_on_a_short_text() {
    // Two entries: one at Cargo's own place, one with a path and a feature
    // of this crate, which the root's reading of a command knows.
    let manifest = "[package]\nname = \"short\"\n\n[[bench]]\nname = \"one\"\nharness = false\n\n\
                    [[bench]]\nname = \"two\"\nharness = false\npath = \"benches/deep/two.rs\"\n\
                    required-features = [\"wasm\"]\n\n[features]\nwasm = []\n";
    let entries = entries(manifest);
    let read: Vec<(&str, &str, &[&str])> = entries
        .iter()
        .map(|entry| (entry.name, entry.path.as_str(), entry.features.as_slice()))
        .collect();
    let (none, wasm): (&[&str], &[&str]) = (&[], &["wasm"]);
    assert_eq!(
        read,
        [
            ("one", "benches/one.rs", none),
            ("two", "benches/deep/two.rs", wasm)
        ]
    );
    assert!(unread(manifest, &entries).is_empty());
    // A head with text behind it and a name in other quotes are heads the
    // walk reads no entry for; a list of features that ends on a later
    // line is open.
    for lost in [
        "[[bench]] # a note\nname = \"three\"\n",
        "[[bench]]\nname = 'three'\n",
    ] {
        let longer = format!("{manifest}\n{lost}");
        assert_eq!(unread(&longer, &self::entries(&longer)).len(), 1, "{lost}");
    }
    let open = manifest.replace("[\"wasm\"]", "[\n    \"wasm\",\n]");
    assert_eq!(unread(&open, &self::entries(&open)).len(), 1);
    let page = |first: &str, second: &str| {
        format!(
            "### In `benches/`\n\n{TARGETS}\n|---|---|\n{first}\n\n### In `benches/deep/`\n\n\
             {TARGETS}\n|---|---|\n{second}\n\nBehind the tables.\n"
        )
    };
    let count = |first: &str, second: &str| {
        let page = page(first, second);
        let (rows, form) = rows(&page);
        form.len() + faults(&rows, &entries).len()
    };
    let (one, two) = ("| `one` | A row. |", "| `two` (feature `wasm`) | A row. |");
    // The page's form holds: a row an entry, under its folder, with its
    // feature.
    assert_eq!(count(one, two), 0);
    // A target in two rows, and a target that is no entry: a fault each.
    assert_eq!(count("| `one` | A row. |\n| `one` | Again. |", two), 1);
    assert_eq!(count("| `one` | A row. |\n| `three` | None. |", two), 1);
    // A row without its entry's feature, and a row under another folder
    // than its file's: a fault each.
    assert_eq!(count(one, "| `two` | A row. |"), 1);
    assert_eq!(count(&format!("{one}\n{two}"), ""), 1);
    // A row that names no target beside the rows that do: a fault. In a
    // needed row's place: that fault, and its entry has no row.
    assert_eq!(count(&format!("{one}\n| plain | No target. |"), two), 1);
    assert_eq!(count(one, "| plain | No target. |"), 2);
    // A table without its ruled line: a fault, and its rows are read.
    let unruled = page(one, two).replacen("|---|---|\n", "", 1);
    let (rows_read, form) = rows(&unruled);
    assert_eq!((rows_read.len(), form.len()), (2, 1));
    // A heading inside a fenced block names no folder.
    let fenced = format!(
        "### In `benches/`\n\n```sh\n# a `comment` line\n```\n\n{TARGETS}\n|---|---|\n{one}\n"
    );
    assert_eq!(
        rows(&fenced).0.first().map(|row| row.folder),
        Some("benches/")
    );
    // The features in another order, and a file of another name in the
    // folder, are no fault.
    let wide = "[[bench]]\nname = \"one\"\npath = \"benches/first.rs\"\n\
                required-features = [\"b\", \"a\"]\n";
    let wide = format!("[package]\nname = \"short\"\n\n{wide}");
    let row = "### In `benches/`\n\n| Target | What it times |\n|---|---|\n\
               | `one` (features `a` and `b`) | A row. |\n";
    assert!(faults(&rows(row).0, &self::entries(&wide)).is_empty());
    // A command: its target is an entry, and it gives the feature the
    // entry requires ahead of its `--`.
    for (command, said) in [
        ("cargo bench -p smg-grand-central --bench one", None),
        (
            "cargo bench -p smg-grand-central --features wasm --bench two",
            None,
        ),
        (
            "cargo bench -p smg-grand-central --locked",
            Some("no bench target"),
        ),
        (
            "cargo bench -p smg-grand-central --bench three",
            Some("no bench target three"),
        ),
        (
            "cargo bench -p smg-grand-central --bench two",
            Some("requires the feature wasm"),
        ),
        (
            "cargo bench -p smg-grand-central --bench two -- --features wasm",
            Some("requires the feature wasm"),
        ),
        (
            "cargo bench -p another-package --bench one",
            Some("another package"),
        ),
    ] {
        let faults = bench_faults(command, &entries);
        match said {
            None => assert!(faults.is_empty(), "`{command}`: {faults:?}"),
            Some(said) => assert!(
                faults.len() == 1 && faults[0].contains(said),
                "`{command}`: the reading says {faults:?}, and one line that holds {said:?} is due"
            ),
        }
    }
}

#[test]
fn the_check_of_the_gates_holds_each_rule_on_a_short_text() {
    let manifest = "[package]\nname = \"short\"\n\n[[bench]]\nname = \"one\"\nharness = false\n\n\
                    [[bench]]\nname = \"two\"\nharness = false\npath = \"benches/deep/two.rs\"\n";
    let entries = entries(manifest);
    let file = |name: &str, source: &str, values: &[&str]| {
        let gates: Vec<String> = values
            .iter()
            .map(|value| format!("\n[[gate]]\nthreshold = {value}\n"))
            .collect();
        GateFile {
            name: name.to_owned(),
            text: format!(
                "sources = [\n    \"crates/grand_central/{source}\",\n]\n{}",
                gates.concat()
            ),
        }
    };
    let files = [
        file("one.toml", "benches/one.rs", &["0.15", "0.10"]),
        file("two.toml", "benches/deep/two.rs", &["0.4"]),
        // Another crate's gate file: no row is due for it.
        GateFile {
            name: "other.toml".to_owned(),
            text: "sources = [\"crates/other/benches/x.rs\"]\nthreshold = 0.10\n".to_owned(),
        },
    ];
    assert_eq!(thresholds(&files[0].text).as_deref(), Some("10\u{2013}15%"));
    assert_eq!(thresholds(&files[1].text).as_deref(), Some("40%"));
    assert_eq!(thresholds("threshold = 0.125\n"), None);
    assert_eq!(thresholds("threshold = 1.5\n"), None);
    assert_eq!(thresholds("no line sets one\n"), None);
    let page = |first: &str, second: &str| {
        format!("{GATES}\n|---|---|---|---|\n{first}\n{second}\n\nBehind.\n")
    };
    let count =
        |first: &str, second: &str| gate_faults(&page(first, second), &entries, &files).len();
    let one = "| [One](../x/one.toml) | `one` | Every row. | 10\u{2013}15% |";
    let two = "| [Two](../x/two.toml) | `two` | Every row. | 40% |";
    // The page's form holds: a row a gate file, its target a source of the
    // file, its last cell the file's thresholds.
    assert_eq!(count(one, two), 0);
    // A target that is an entry and no source of the file, and a target
    // that is no entry: a fault each.
    assert_eq!(count(&one.replace("`one`", "`two`"), two), 1);
    assert_eq!(count(&one.replace("`one`", "`three`"), two), 1);
    // Thresholds the file does not hold: a fault.
    assert_eq!(count(&one.replace("15%", "20%"), two), 1);
    // A gate file of this crate with no row: a fault. Two rows of one
    // file: that fault, and the other file has no row.
    assert_eq!(count(one, ""), 1);
    assert_eq!(count(one, one), 2);
    // A row that links no gate file of the folder: that fault, and the
    // file it stood for has no row.
    assert_eq!(count(one, &two.replace("two.toml", "gone.toml")), 2);
    // No table at all: each gate file of this crate has no row.
    assert_eq!(gate_faults("No table.\n", &entries, &files).len(), 2);
}
