//! Check the benchmarks page against Cargo.toml and the gate files. Literal matches can
//! miss errors or flag valid TOML and Markdown written in other forms.

use std::{fs, io, path::Path};

use crate::{benchmarks, command_faults, commands, fence, spans};

const TARGETS: &str = "| Target | What it times |";

const GATES: &str = "| Gate | Bench target | Rows it holds | Threshold by row |";

const COMMANDS: usize = 4;

const GATE_FOLDER: &str = "../../.github/bench-gates";

const SOURCES: &str = "crates/grand_central/benches/";

struct Entry<'a> {
    name: &'a str,
    path: String,
    features: Vec<&'a str>,
    text: &'a str,
}

/// Only the first assignment to `key` counts, even if it has no double-quoted values.
fn quoted<'a>(entry: &'a str, key: &str) -> Vec<&'a str> {
    entry
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(name, _)| name.trim() == key)
        .into_iter()
        .flat_map(|(_, value)| value.split('"').skip(1).step_by(2))
        .collect()
}

/// Expect `[[bench]]` alone on a line and a double-quoted name. A leading `[` ends the entry.
/// If no path is read, use Cargo's default `benches/<name>.rs`.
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

/// Count lines starting with `[[bench]]` after indentation to catch skipped entries.
/// In parsed entries, `required-features` must close on the line that `quoted` reads.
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

struct Row<'a> {
    folder: &'a str,
    target: &'a str,
    features: Vec<&'a str>,
}

fn ruled(line: &str) -> bool {
    line.contains('-') && line.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// Outside fences, the last heading's first code span sets the folder, or none if absent.
/// Read consecutive `|` lines after `TARGETS`. A bare header is allowed. If the first line
/// isn't a separator, flag it but still read it as data. Separator cell counts don't matter.
/// In the first cell, the first code span names the target and the rest name features.
fn rows(page: &str) -> (Vec<Row<'_>>, Vec<String>) {
    let (mut rows, mut faults) = (Vec::new(), Vec::new());
    let (mut folder, mut fenced) = ("", false);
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

/// Rows must match parsed manifest targets one to one, with required features in any order.
/// The heading must name the source folder with a trailing slash. File and target names may differ.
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

struct GateFile {
    name: String,
    text: String,
}

/// Report the minimum and maximum as whole percentages (`10–15%` or `10%` if equal).
/// Expect `threshold` at column one and `0.` with up to two digits after `=` (`0.4` is 40%).
/// Return `None` if no assignment matches or any matching value is unreadable.
fn thresholds(text: &str) -> Option<String> {
    let mut percents = Vec::new();
    for line in text.lines() {
        let Some(value) = line.strip_prefix("threshold") else {
            continue;
        };
        let Some(value) = value.trim_start().strip_prefix('=') else {
            continue;
        };
        let hundredths = value.trim().strip_prefix("0.")?;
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

/// Require a row for each gate file containing the path prefix `SOURCES`. Match links by file
/// name and reject duplicates. The file must quote the manifest target's source path, and cell
/// four must match `thresholds`. Read consecutive `|` lines after the first `GATES` header even
/// inside a fence, skipping separator lines.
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

/// `command_faults` checks the whole line. Cargo passes words after `--` to the benchmark.
/// Before `--`, read the word after each flag's first occurrence. `--bench` must name a
/// manifest target. List any required features explicitly in `--features`, even if implied.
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

/// Cargo.toml reserves separate folders for bench modules.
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
    // Use a feature from the real manifest so `command_faults` recognizes it.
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
    assert_eq!(count(one, two), 0);
    assert_eq!(count("| `one` | A row. |\n| `one` | Again. |", two), 1);
    assert_eq!(count("| `one` | A row. |\n| `three` | None. |", two), 1);
    assert_eq!(count(one, "| `two` | A row. |"), 1);
    assert_eq!(count(&format!("{one}\n{two}"), ""), 1);
    // An unnamed row in place of a required one also leaves a target missing.
    assert_eq!(count(&format!("{one}\n| plain | No target. |"), two), 1);
    assert_eq!(count(one, "| plain | No target. |"), 2);
    let unruled = page(one, two).replacen("|---|---|\n", "", 1);
    let (rows_read, form) = rows(&unruled);
    assert_eq!((rows_read.len(), form.len()), (2, 1));
    let fenced = format!(
        "### In `benches/`\n\n```sh\n# a `comment` line\n```\n\n{TARGETS}\n|---|---|\n{one}\n"
    );
    assert_eq!(
        rows(&fenced).0.first().map(|row| row.folder),
        Some("benches/")
    );
    let wide = "[[bench]]\nname = \"one\"\npath = \"benches/first.rs\"\n\
                required-features = [\"b\", \"a\"]\n";
    let wide = format!("[package]\nname = \"short\"\n\n{wide}");
    let row = "### In `benches/`\n\n| Target | What it times |\n|---|---|\n\
               | `one` (features `a` and `b`) | A row. |\n";
    assert!(faults(&rows(row).0, &self::entries(&wide)).is_empty());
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
    assert_eq!(count(one, two), 0);
    assert_eq!(count(&one.replace("`one`", "`two`"), two), 1);
    assert_eq!(count(&one.replace("`one`", "`three`"), two), 1);
    assert_eq!(count(&one.replace("15%", "20%"), two), 1);
    assert_eq!(count(one, ""), 1);
    assert_eq!(count(one, one), 2);
    // An unknown file name here also leaves the expected gate file without a row.
    assert_eq!(count(one, &two.replace("two.toml", "gone.toml")), 2);
    assert_eq!(gate_faults("No table.\n", &entries, &files).len(), 2);
}
