//! The crate's pages, checked against the crate, so each says what this
//! build holds. `README.md` is the first page, short enough to read whole.
//! `docs/policy-spec.md` is the policy spec's page, cut out of the reference
//! and held to the README's bounds. `docs/stages.md` is the stages' page,
//! `docs/service.md` the service's page, `docs/embedding.md` the page of a
//! host that embeds the engine, `docs/worker-rows.md` the page of worker
//! rows and worker jobs, `docs/extending.md` the page of a host's own
//! stages and plugins, `docs/guarantees.md` the page of what a decision
//! books and of a spec's update, `docs/metrics.md` the page of sampled
//! decisions and the metrics, `docs/presets.md` the page of the presets and
//! `docs/benchmarks.md` the page of the benchmarks and their gates, each
//! cut out and held the same way. `docs/try-it.md` is the page of a first
//! run behind a gateway: no part of the reference, and held the same way.
//! `docs/how-a-decision-works.md` is the page of one decision's steps and
//! its answers, held as the try-it page is.
//! `docs/run-in-the-gateway.md` is the page of the gateway's three flags
//! and its start, held as the try-it page is. Each page `docs/` gains beside
//! these is held the same way with no row of its own here: a walk of the
//! folder finds it, the design's three pages aside, and its own mark states
//! the documents it shows running. A refused document on such a page still
//! raises the one count of refusals here.
//! `REFERENCE.md` holds the rest of the detail. Seventeen things are read:
//!
//! - every fenced `yaml` block of a page is a whole policy document: it
//!   parses, and the stock catalog validates it (a fragment is fenced as
//!   text). A block under the mark `<!-- a host that states tenants -->`
//!   turns on a limit by tenant: it runs over a catalog that states each
//!   request's tenant, as an SMG gateway's does, and the stock catalog
//!   refuses it at the limit's `by`;
//! - a `yaml` block of any page under the mark `<!-- refused -->` is a
//!   document the validator refuses, and the fenced text after it ends with
//!   the validator's words: the guarantees page shows two, and the policy
//!   spec's page two;
//! - the three stage tables of the README and of the stages' page, each
//!   between its `begin` and `end` marks, name the catalog's filters,
//!   scorers and pickers: every name, no other, in the catalog's order;
//! - a `yaml` block of the presets' page under `<!-- preset: <name> -->` is
//!   the crate's preset of that name but for its `generation` line, which
//!   the page leaves out, and the page shows every preset. The README's
//!   preset table names every preset too, in the crate's order. A page the
//!   folder gained that shows a preset under the same mark is held to the
//!   crate's preset the same way;
//! - the presets' page's two tables of stages name the scorers and the
//!   picker each constructor builds, in a file of its own
//!   (`readme_cases/presets.rs`);
//! - the service's page names, each in a row of its tables, every flag of
//!   the standalone binary and every call of the controller's contract, and
//!   the metrics page's table of series names, each in a row, every series
//!   the controller exports: each list is read off the files that declare
//!   it. Each is read the other way too: a row of the service page's flag
//!   tables or of its call table, or of the table of series, names none
//!   that is gone;
//! - the embedding page's table of Cargo features names every feature of
//!   the crate's manifest and no other, a row a feature, each with the
//!   features of the crate it turns on and no other word, and the page
//!   names the default build's feature;
//! - the worker rows' page states the bounds of its table, and the weights
//!   a row is charged, as the crate's own constants hold them;
//! - the extending page's table of registration calls names each call the
//!   case reads off the stage table's source, and no row the case reads
//!   names another;
//! - the extending page's table of the engine's own refusal names lists
//!   each name the engine keeps and no other, in a file of its own
//!   (`readme_cases/kept_names.rs`);
//! - the page of reference tables lists the catalog's stages in its three
//!   stage tables, as the README does. Its flag table names each flag the
//!   standalone binary's own command line declares and no other, and its
//!   refusal names are the ones the engine keeps, in a file of its own
//!   (`readme_cases/reference_tables.rs`);
//! - the guarantees page's table of limits shows the rows its case holds,
//!   in a file of its own (`readme_cases/limits.rs`), and each row's
//!   constants stand in the crate's source as written there;
//! - the benchmarks page's tables of bench targets name the `[[bench]]`
//!   entries its case reads in the manifest and no other, each under its
//!   file's folder and with the features it requires; its table of gates
//!   has a row for each gate file its case finds for this crate's benches,
//!   with a bench target of the file and the thresholds read there; and
//!   its commands name such entries, in a file of its own
//!   (`readme_cases/benchmarks.rs`);
//! - the spec field reference writes each field name of the committed
//!   schema in a code span, in a file of its own
//!   (`readme_cases/spec_fields.rs`);
//! - the README and the ten pages cut out stay inside the bounds a person
//!   reads with ease: no sentence over 30 words, no paragraph over five
//!   sentences or 100 words, no list item over 50 words, no table cell over
//!   30 words, no heading over 30 words, and none of the filler words in a
//!   paragraph, an item, a cell or a heading. Each fenced block names its
//!   language and is closed by a
//!   bare fence: behind an open one the walk would read the page's prose
//!   as code. The try-it page, the page of how a decision works, the page
//!   of running in the gateway and each page the folder gained are held to
//!   the same bounds;
//! - the walk that holds those bounds refuses a short text over each of
//!   them and passes one that stands at a bound, and the reading of a
//!   page's blocks, headings and links is held to short texts the same
//!   way;
//! - each page of the crate, the reference and every page under `docs/`
//!   too, holds one sentence a source row in its paragraphs and its list
//!   items. A renderer joins the rows, and two changes to a paragraph meet
//!   only in a sentence both turn;
//! - every link of a short page or of the reference to a path of the
//!   checkout resolves, and a link that names a heading names one its page
//!   holds;
//! - each command the README shows names what the checkout holds: this
//!   package, features and an example of its manifest, a unit test of the
//!   library, and flags the standalone binary's command line
//!   declares.

use std::{
    fs, mem,
    path::{Path, PathBuf},
};

use smg_grand_central::{
    document::{PolicySpec, PRESETS},
    stages::StageRegistry,
    store::WorkerFacts,
};

#[path = "readme_cases/benchmarks.rs"]
mod bench_targets;

#[path = "readme_cases/spec_fields.rs"]
mod spec_fields;

#[path = "readme_cases/limits.rs"]
mod limits;

#[path = "readme_cases/kept_names.rs"]
mod kept_names;

#[path = "readme_cases/presets.rs"]
mod preset_tables;

#[path = "readme_cases/reference_tables.rs"]
mod reference_cases;

/// The mark on the line before a document the validator refuses.
const REFUSED: &str = "<!-- refused -->";

/// The mark on the line before a preset's document, up to the preset's name.
const PRESET: &str = "<!-- preset: ";

/// The documents the README shows running: a walk that reads fewer has lost
/// a fence, and a document the page gains raises the count.
const README_DOCUMENTS: usize = 2;

/// The documents the reference shows running, counted as the README's are.
const DOCUMENTS: usize = 2;

/// The documents the policy spec's page shows running, counted the same way.
const PAGE_DOCUMENTS: usize = 10;

/// The documents the stages' page shows running, counted the same way.
const STAGES_DOCUMENTS: usize = 1;

/// The documents the service's page shows running: none. Its fences are
/// commands and Rust, and one named `yaml` there would be read as a document.
const SERVICE_DOCUMENTS: usize = 0;

/// The documents the embedding page shows running: none. A fence it gains
/// under the name `yaml` would be read as a document, unless the mark of a
/// refused one stood ahead of it.
const EMBEDDING_DOCUMENTS: usize = 0;

/// The documents the worker rows' page shows running: none, by the same
/// reading.
const WORKER_ROWS_DOCUMENTS: usize = 0;

/// The documents the extending page shows running: none. Its fragments of
/// a document are fenced as text.
const EXTENDING_DOCUMENTS: usize = 0;

/// The documents the guarantees page shows running: none. Its two `yaml`
/// blocks stand under the mark of a refused one.
const GUARANTEES_DOCUMENTS: usize = 0;

/// The documents the metrics page shows running: none. It fences no block.
const METRICS_DOCUMENTS: usize = 0;

/// The documents the presets' page shows running: one a preset.
const PRESETS_DOCUMENTS: usize = 10;

/// The documents the benchmarks page shows running: none. Its fenced
/// blocks are commands.
const BENCHMARKS_DOCUMENTS: usize = 0;

/// The documents the try-it page shows running: the spec a gateway prints
/// for its round-robin flags, and that file whole behind the page's edit.
/// The edit itself is fenced as a diff.
const TRY_IT_DOCUMENTS: usize = 2;

/// The documents the page of how a decision works shows running: none. Its
/// fragment of a profile is fenced as text.
const DECISION_DOCUMENTS: usize = 0;

/// The documents the page of running in the gateway shows running: none.
/// Its two commands are fenced as `sh` and its refusal as text.
const IN_GATEWAY_DOCUMENTS: usize = 0;

/// The design's pages under `docs/`: each is held to one sentence a row,
/// and no other walk of this file reads it.
const DESIGN: [&str; 3] = ["admission.md", "design.md", "rate-limit.md"];

/// The mark by which a page the folder gained states the documents it
/// shows running, up to the count. A page without the mark shows none.
const SHOWS: &str = "<!-- documents: ";

/// The mark on the line before a document that turns on a limit by tenant.
/// It runs under a host that states each request's tenant, as an SMG
/// gateway does, and the stock catalog refuses it at the limit's `by`.
const TENANTS: &str = "<!-- a host that states tenants -->";

/// The documents the pages show under that mark: the worked example of the
/// page of a rate limit by tenant.
const TENANT_DOCUMENTS: usize = 1;

/// The commands the README shows, counted as its documents are.
const README_COMMANDS: usize = 4;

/// The documents the pages show refused: two stand on the guarantees page
/// and four on the policy spec's page.
const REFUSALS: usize = 6;

/// The flags the standalone binary declares, at the least: a walk that
/// finds fewer has lost the shape of a source file, and a change that
/// takes a flag away lowers the count.
const FLAGS: usize = 55;

/// The flags the argument parser adds by itself: a row of the page names
/// them, and no line of the command line's declaration does.
const PARSERS_OWN: [&str; 2] = ["--help", "--version"];

/// The calls the controller's contract holds, at the least.
const CALLS: usize = 15;

/// The series the standalone controller exports, at the least.
const SERIES: usize = 22;

/// The features the crate's manifest declares beside `default`, at the
/// least: a walk that finds fewer has lost the shape of the manifest.
const FEATURES: usize = 9;

/// The most words a sentence of a short page holds: the README, the ten
/// pages cut out of the reference, the try-it page, the page of how a
/// decision works, the page of running in the gateway and each page the
/// folder gained are the short pages. Nothing but a sentence's end splits
/// one, so a chain joined by semicolons is one sentence.
const SENTENCE_WORDS: usize = 30;

/// The most sentences a paragraph of a short page holds.
const PARAGRAPH_SENTENCES: usize = 5;

/// The most words a paragraph of a short page holds.
const PARAGRAPH_WORDS: usize = 100;

/// The most words a list item of a short page holds.
const ITEM_WORDS: usize = 50;

/// The most words a table cell of a short page holds.
const CELL_WORDS: usize = 30;

/// Words that fill a sentence and say nothing: a short page holds none.
const FILLER: [&str; 13] = [
    "robust",
    "seamless",
    "seamlessly",
    "leverage",
    "leverages",
    "leveraging",
    "comprehensive",
    "delve",
    "utilize",
    "utilizes",
    "utilizing",
    "cutting-edge",
    "simply",
];

/// The first page: what the crate is, in a text a person reads whole.
fn readme() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")
}

/// The page of detail behind the first one.
fn reference() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("REFERENCE.md")
}

/// The policy spec's page: its fields, its bindings and its plans.
fn policy_spec() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/policy-spec.md")
}

/// The stages' page: each stock filter, scorer and picker with its rules.
fn stages() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/stages.md")
}

/// The page of reference tables: the stages, the standalone binary's own
/// flags, the gateway's answers, the refusal names and the service's limits,
/// each in a short table.
fn reference_tables() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/reference-tables.md")
}

/// The service's page: the standalone binary's flags, its worker discovery
/// and the calls it serves.
fn service() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/service.md")
}

/// The embedding page: the calls of a host that decides in its own process,
/// the signals its decisions read and the Cargo features it builds with.
fn embedding() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/embedding.md")
}

/// The worker rows' page: a row's bounds, the door that writes it, the
/// controller's probes and the worker jobs of a host with a local store.
fn worker_rows() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/worker-rows.md")
}

/// The extending page: a Rust stage and its registration, a WebAssembly
/// component and a gRPC plugin.
fn extending() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/extending.md")
}

/// The guarantees page: what a decision books, what the service refuses,
/// a gateway whose stream ends and a spec's update.
fn guarantees() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/guarantees.md")
}

/// The metrics page: sampled decisions, the service's series, the plugins'
/// stats and the gateway's routing metrics.
fn metrics() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/metrics.md")
}

/// The presets' page: what a preset holds, the presets a host builds in
/// code and each preset's spec.
fn presets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/presets.md")
}

/// The benchmarks page: what each bench target times, the regression
/// gates and how a gate judges.
fn benchmarks() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/benchmarks.md")
}

/// The try-it page: two mock workers behind one gateway, a decision read
/// back, and one rule changed.
fn try_it() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/try-it.md")
}

/// The page of how a decision works: one decision's steps in order, the
/// answers a gateway gives and the terms an operator meets.
fn how_a_decision_works() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/how-a-decision-works.md")
}

/// The page of running in the gateway: the three flags, what a start
/// refuses and what changes for an operator's metrics.
fn in_gateway() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/run-in-the-gateway.md")
}

/// The pages this file names, each with the name a failure gives it and
/// the documents it shows running.
fn named() -> Vec<(String, PathBuf, usize)> {
    [
        ("README", readme(), README_DOCUMENTS),
        ("policy spec's page", policy_spec(), PAGE_DOCUMENTS),
        ("stages' page", stages(), STAGES_DOCUMENTS),
        ("service's page", service(), SERVICE_DOCUMENTS),
        ("embedding page", embedding(), EMBEDDING_DOCUMENTS),
        ("worker rows' page", worker_rows(), WORKER_ROWS_DOCUMENTS),
        ("extending page", extending(), EXTENDING_DOCUMENTS),
        ("guarantees page", guarantees(), GUARANTEES_DOCUMENTS),
        ("metrics page", metrics(), METRICS_DOCUMENTS),
        ("presets' page", presets(), PRESETS_DOCUMENTS),
        ("benchmarks page", benchmarks(), BENCHMARKS_DOCUMENTS),
        ("try-it page", try_it(), TRY_IT_DOCUMENTS),
        (
            "page of how a decision works",
            how_a_decision_works(),
            DECISION_DOCUMENTS,
        ),
        (
            "page of running in the gateway",
            in_gateway(),
            IN_GATEWAY_DOCUMENTS,
        ),
        ("reference", reference(), DOCUMENTS),
    ]
    .map(|(name, path, shown)| (name.to_owned(), path, shown))
    .into()
}

/// The documents a page the folder gained says it shows running: the count
/// its mark states, and none for a page with no mark.
fn stated(page: &str) -> usize {
    page.lines()
        .find_map(|line| line.strip_prefix(SHOWS)?.strip_suffix(" -->")?.parse().ok())
        .unwrap_or(0)
}

/// The pages `docs/` gained beside the named ones and the design's, in the
/// order of their names: a new page is read with no row of its own here.
/// Its file's name is the name a failure gives it, and its own mark states
/// the documents it shows running. A folder that is not readable gives no
/// page, and the case of the gained pages refuses that. A page that is not
/// readable states none here, and each walk that reads it says so.
fn gained() -> Vec<(String, PathBuf, usize)> {
    let named = named();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs");
    let Ok(entries) = fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut gained = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|kind| kind != "md") {
            continue;
        }
        if named.iter().any(|(_, held, _)| *held == path) {
            continue;
        }
        if DESIGN.iter().any(|name| path.ends_with(name)) {
            continue;
        }
        let shown = fs::read_to_string(&path).map_or(0, |page| stated(&page));
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        gained.push((name, path, shown));
    }
    gained.sort();
    gained
}

/// The pages the walks of documents, of refusals and of links read.
fn pages() -> Vec<(String, PathBuf, usize)> {
    let mut pages = named();
    pages.extend(gained());
    pages
}

/// One fenced block of the page.
struct Block<'a> {
    /// The fence's language: `yaml`, `text`, `rust` or `sh`.
    language: &'a str,
    /// The last line with text before the fence: a mark, or prose.
    before: &'a str,
    body: String,
}

/// How many spaces and tabs `line` begins with.
fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches([' ', '\t']).len()
}

/// The page's fenced blocks, in its order. A fence line is read as every
/// walk of a page reads one ([`fence`]), so a block that stands indented,
/// as under a list item, is a block too: its lines lose the indentation of
/// the fence that opens it.
fn blocks(page: &str) -> Vec<Block<'_>> {
    let mut blocks = Vec::new();
    let mut before = "";
    // The block that stands open, and where its opening fence begins.
    let mut open: Option<(Block<'_>, usize)> = None;
    for line in page.lines() {
        match (open.take(), fence(line)) {
            (Some((block, _)), Some("")) => blocks.push(block),
            // A fence that names a language inside a block is the block's
            // text here. On a short page the walk of the fences refuses it.
            // The reference has no such walk: a lost fence shows there
            // where a document stops running or a count of documents moves.
            (Some((mut block, margin)), _) => {
                block.body.push_str(&line[indent(line).min(margin)..]);
                block.body.push('\n');
                open = Some((block, margin));
            }
            (None, Some(language)) => {
                let block = Block {
                    language,
                    before,
                    body: String::new(),
                };
                open = Some((block, indent(line)));
            }
            (None, None) if line.trim().is_empty() => {}
            (None, None) => before = line.trim(),
        }
    }
    blocks
}

/// The words a document is refused in: the validator's, or the parser's
/// where the text is no document. `None` for a document that runs.
fn refusal(document: &str) -> Option<String> {
    match serde_yaml::from_str::<PolicySpec>(document) {
        Ok(spec) => spec.validate().err().map(|error| error.to_string()),
        Err(error) => Some(error.to_string()),
    }
}

/// The names a stage table of the page lists, in the table's order: the
/// first cell of each row between the kind's marks, where it is a code span.
fn listed<'a>(page: &'a str, kind: &str) -> Vec<&'a str> {
    let begin = format!("<!-- {kind}: begin -->");
    let end = format!("<!-- {kind}: end -->");
    page.lines()
        .skip_while(|line| *line != begin)
        .take_while(|line| *line != end)
        .filter_map(|row| row.strip_prefix("| `")?.split('`').next())
        .collect()
}

#[test]
fn every_document_of_the_page_runs_over_the_stock_catalog() {
    for (name, path, shown) in pages() {
        let page = fs::read_to_string(path).expect("the page is readable");
        let blocks = blocks(&page);
        let documents: Vec<&Block<'_>> = blocks
            .iter()
            .filter(|block| {
                block.language == "yaml" && block.before != REFUSED && block.before != TENANTS
            })
            .collect();
        let refused: Vec<String> = documents
            .iter()
            .filter_map(|block| {
                refusal(&block.body).map(|words| format!("{words}\n{}", block.body))
            })
            .collect();
        assert!(
            refused.is_empty(),
            "the {name} shows as running documents the validator refuses:\n{}",
            refused.join("\n")
        );
        assert_eq!(
            documents.len(),
            shown,
            "the {name} shows {shown} documents that run: a fence was lost, or a new document raises the count; a page the folder gained states its count by a row `{SHOWS}N -->`"
        );
    }
    // The reading itself, on a short text: a block under a list item is a
    // block, with the mark above it, and its lines lose the fence's
    // indentation. A fence that stands indented closes a block too.
    let page = "- An item:\n\n  <!-- refused -->\n  ```yaml\n  profiles:\n    default: {pick: random}\n  ```\n\nA command:\n```sh\ncargo test\n  ```\nBehind them.\n";
    let blocks = blocks(page);
    let read: Vec<(&str, &str, &str)> = blocks
        .iter()
        .map(|block| (block.language, block.before, block.body.as_str()))
        .collect();
    assert_eq!(
        read,
        [
            ("yaml", REFUSED, "profiles:\n  default: {pick: random}\n"),
            ("sh", "A command:", "cargo test\n"),
        ],
        "an indented block"
    );
    // The mark's reading, on short texts: the first mark's count, and none
    // for a page with no mark or under a mark that states no number.
    assert_eq!(stated("# A page\n\n<!-- documents: 3 -->\n"), 3, "a mark");
    assert_eq!(stated("# A page\n\n<!-- documents: -->\n"), 0, "no number");
    assert_eq!(stated("# A page\n"), 0, "no mark");
}

#[test]
fn a_document_by_tenant_runs_under_a_host_that_states_tenants() {
    // A catalog that states each request's tenant, as an SMG gateway's does.
    let stating = StageRegistry::builtin().stating_tenants();
    let mut shown = 0;
    for (name, path, _) in pages() {
        let page = fs::read_to_string(path).expect("the page is readable");
        for block in blocks(&page) {
            if block.language != "yaml" || block.before != TENANTS {
                continue;
            }
            shown += 1;
            // The stock catalog states no tenant: it refuses the limit at
            // its `by`.
            let words = refusal(&block.body);
            assert!(
                words.as_deref().is_some_and(|words| words.ends_with(
                    ".by: a limit by tenant, under a host that states no tenant is not in this build"
                )),
                "the stock catalog on a document by tenant of the {name} says {words:?}"
            );
            let spec: PolicySpec =
                serde_yaml::from_str(&block.body).expect("a document by tenant parses");
            let refused = spec
                .validate_in(&stating, &[])
                .err()
                .map(|error| error.to_string());
            // The engine over worker lists counts a limit. A build without
            // it refuses a limit of an admission that is on, at its `limits`.
            #[cfg(feature = "in-process")]
            assert_eq!(
                refused, None,
                "a document by tenant of the {name}, under a host that states each request's tenant"
            );
            #[cfg(not(feature = "in-process"))]
            assert!(
                refused.as_deref().is_some_and(|words| words
                    .ends_with(".limits: a limit of an admission that is on is not in this build")),
                "a document by tenant of the {name}, in a build without the engine over worker lists, says {refused:?}"
            );
        }
    }
    assert_eq!(
        shown, TENANT_DOCUMENTS,
        "the pages show {TENANT_DOCUMENTS} document by tenant: a mark was lost, or a new one raises the count"
    );
}

#[test]
fn a_refused_document_is_refused_in_the_words_the_page_shows() {
    let mut shown = 0;
    for (name, path, _) in pages() {
        let page = fs::read_to_string(path).expect("the page is readable");
        let blocks = blocks(&page);
        for (at, block) in blocks.iter().enumerate() {
            if block.language != "yaml" || block.before != REFUSED {
                continue;
            }
            shown += 1;
            let words = refusal(&block.body);
            assert!(
                words.is_some(),
                "the {name} shows as refused a document that runs:\n{}",
                block.body
            );
            let text = blocks
                .get(at + 1)
                .filter(|next| next.language == "text")
                .map(|next| next.body.trim_end());
            assert!(
                text.zip(words.as_deref())
                    .is_some_and(|(text, words)| text.ends_with(words)),
                "the text after a refused document ends with the validator's words {words:?}, and the {name} shows {text:?}"
            );
        }
    }
    assert_eq!(
        shown, REFUSALS,
        "the pages show {REFUSALS} refused documents: a mark was lost, or a new one raises the count"
    );
}

#[test]
fn the_stage_tables_name_the_catalogs_stages_and_no_other() {
    let catalog = StageRegistry::builtin();
    let kinds: [(&str, Vec<&str>); 3] = [
        ("filters", catalog.filters().collect()),
        ("scorers", catalog.scorers().collect()),
        ("pickers", catalog.pickers().collect()),
    ];
    // The README's rows are short, the stages' page holds each stage's
    // rules and the reference tables name each stage's settings: all three
    // list the same stages.
    for (name, path) in [
        ("README", readme()),
        ("stages' page", stages()),
        ("page of reference tables", reference_tables()),
    ] {
        let page = fs::read_to_string(path).expect("the page is readable");
        for (kind, held) in &kinds {
            let listed = listed(&page, kind);
            let missing: Vec<&str> = held
                .iter()
                .copied()
                .filter(|stage| !listed.contains(stage))
                .collect();
            let unknown: Vec<&str> = listed
                .iter()
                .copied()
                .filter(|stage| !held.contains(stage))
                .collect();
            assert!(
                missing.is_empty() && unknown.is_empty(),
                "the {name}'s {kind} table: the catalog holds {missing:?} and the table does not; \
                 the table lists {unknown:?} and the catalog does not"
            );
            assert_eq!(
                &listed, held,
                "the {name}'s {kind} table lists the catalog's {kind} once each, in the catalog's order"
            );
        }
    }
}

#[test]
fn each_preset_document_is_the_crates_preset() {
    // The presets' page shows every preset. A page the folder gained may
    // show one under the same mark, and that document is held the same way.
    let mut pages = vec![(String::from("presets' page"), presets(), true)];
    pages.extend(gained().into_iter().map(|(of, path, _)| (of, path, false)));
    for (of, path, every) in pages {
        let page = fs::read_to_string(path).expect("a page that shows a preset is readable");
        let blocks = blocks(&page);
        let shown: Vec<(&str, &Block<'_>)> = blocks
            .iter()
            .filter(|block| block.language == "yaml")
            .filter_map(|block| {
                let name = block.before.strip_prefix(PRESET)?.strip_suffix(" -->")?;
                Some((name, block))
            })
            .collect();
        if every {
            let names: Vec<&str> = shown.iter().map(|(name, _)| *name).collect();
            assert_eq!(
                names, PRESETS,
                "the presets' page shows every preset of the crate once, in the crate's order"
            );
        }
        for (name, block) in shown {
            let preset = PolicySpec::preset(name)
                .unwrap_or_else(|_| panic!("the {of} marks `{name}`, which is no preset"));
            let mut document: PolicySpec =
                serde_yaml::from_str(&block.body).expect("a preset's document parses");
            // A file that writes the line raises it at every change, so the
            // page leaves it out: the documents are the presets but for that
            // line.
            assert_eq!(
                document.generation, 0,
                "the {of}'s `{name}` document writes no generation line"
            );
            document.generation = preset.generation;
            assert_eq!(
                document, preset,
                "the {of}'s `{name}` document is the crate's preset"
            );
        }
    }
    // The README shows no preset's document: a table names each in a row.
    let first = fs::read_to_string(readme()).expect("the README is readable");
    assert_eq!(
        table(&first, "| Preset |", 1),
        PRESETS,
        "the README's preset table names every preset of the crate once, in the crate's order"
    );
}

/// The field a line of the command line's declaration names, where it
/// names one: `load_monitor_interval: u64,` names `load_monitor_interval`.
fn field(line: &str) -> Option<&str> {
    let (name, _) = line.split_once(": ")?;
    (!name.is_empty() && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')).then_some(name)
}

/// The declaration of the standalone binary's own command line: every flag
/// but the discovery build's.
const COMMAND_LINE: &str = include_str!("../src/service/controller/run.rs");

/// The standalone binary's flags, off the declaration of its command line
/// and of the discovery build's flags.
fn flags() -> Vec<String> {
    [
        COMMAND_LINE,
        include_str!("../src/service/controller/discovery/flags.rs"),
    ]
    .into_iter()
    .flat_map(declared)
    .collect()
}

/// The flags one declaration holds: the field under an `arg` attribute is
/// one flag, spelled with dashes.
fn declared(declaration: &str) -> impl Iterator<Item = String> + '_ {
    let mut under_arg = false;
    declaration.lines().map(str::trim).filter_map(move |line| {
        if line.starts_with("#[arg(") {
            under_arg = true;
            return None;
        }
        let name = field(line).filter(|_| under_arg)?;
        under_arg = false;
        Some(format!("--{}", name.replace('_', "-")))
    })
}

/// The calls of the controller's contract: each `rpc` of its service.
fn calls() -> Vec<&'static str> {
    include_str!("../contracts/grand_central.proto")
        .lines()
        .filter_map(|line| line.trim().strip_prefix("rpc ")?.split('(').next())
        .collect()
}

/// The series the standalone controller exports: each name its metrics
/// module declares.
fn series() -> Vec<&'static str> {
    include_str!("../src/service/controller/metrics.rs")
        .split("&str =")
        .skip(1)
        .filter_map(|rest| rest.trim_start().strip_prefix('"')?.split('"').next())
        .collect()
}

/// The entries of the manifest's `[features]` table: each name with every
/// word its list holds, in either kind of quotes, a quoted name read
/// bare. A `#` begins a comment: no word of the table holds one.
fn feature_entries() -> Vec<(&'static str, Vec<&'static str>)> {
    let manifest = include_str!("../Cargo.toml");
    let table = manifest
        .split_once("\n[features]\n")
        .map_or("", |(_, behind)| behind);
    // The table ends where the next one's head stands.
    let table = table.split("\n[").next().unwrap_or_default();
    let mut entries: Vec<(&str, Vec<&str>)> = Vec::new();
    for line in table.lines() {
        let line = line.split('#').next().unwrap_or_default();
        let listed = match line.split_once('=') {
            Some((name, listed)) => {
                entries.push((name.trim().trim_matches(['"', '\'']), Vec::new()));
                listed
            }
            None => line,
        };
        if let Some((_, words)) = entries.last_mut() {
            words.extend(listed.split(['"', '\'']).skip(1).step_by(2));
        }
    }
    entries
}

/// The rows of a page's flag tables: each line outside a fenced block that
/// begins a row with a flag's name.
fn flag_rows(page: &str) -> Vec<&str> {
    let mut fenced = false;
    page.lines()
        .filter(|line| {
            if fence(line).is_some() {
                fenced = !fenced;
                return false;
            }
            !fenced && line.starts_with("| `--")
        })
        .collect()
}

/// The code spans of one cell of a table's row, the first cell being 1.
fn spans(row: &str, cell: usize) -> impl Iterator<Item = &str> {
    row.split('|')
        .nth(cell)
        .into_iter()
        .flat_map(|cell| cell.split('`').skip(1).step_by(2))
}

/// The names the page's table under the heading row `heading` holds: the
/// code spans of one cell of each of its rows.
fn table<'a>(page: &'a str, heading: &str, cell: usize) -> Vec<&'a str> {
    page.lines()
        .skip_while(|line| !line.starts_with(heading))
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .flat_map(|row| spans(row, cell))
        .collect()
}

#[test]
fn the_page_names_every_flag_of_the_standalone_binary() {
    let page = fs::read_to_string(service()).expect("the service's page is readable");
    let flags = flags();
    assert!(
        flags.len() >= FLAGS,
        "the command line declares {} flags by this walk",
        flags.len()
    );
    // A flag's row defines it: its name in a sentence alone defines none,
    // and neither does a row inside a fenced block. The two flags the
    // parser adds have their row too.
    let named: Vec<&str> = flag_rows(&page)
        .into_iter()
        .flat_map(|row| spans(row, 1))
        .collect();
    let left_out: Vec<&str> = flags
        .iter()
        .map(String::as_str)
        .chain(PARSERS_OWN)
        .filter(|flag| !named.contains(flag))
        .collect();
    assert!(
        left_out.is_empty(),
        "the service page's flag tables leave out {left_out:?}"
    );
    // The other way: a row of the flag tables names no flag that is gone.
    assert!(
        named.len() >= FLAGS,
        "the service page's flag rows name {} flags by this walk",
        named.len()
    );
    let gone: Vec<&str> = named
        .iter()
        .copied()
        .filter(|name| !PARSERS_OWN.contains(name) && !flags.iter().any(|flag| flag == name))
        .collect();
    assert!(
        gone.is_empty(),
        "the service page's flag tables name {gone:?}, which the command line does not declare"
    );
}

#[test]
fn the_page_names_every_call_of_the_contract() {
    let page = fs::read_to_string(service()).expect("the service's page is readable");
    let calls = calls();
    assert!(
        calls.len() >= CALLS,
        "the contract holds {} calls by this walk",
        calls.len()
    );
    // A call's row defines it: its name in a sentence alone defines none.
    let named = table(&page, "| Scope | Call |", 2);
    let left_out: Vec<&str> = calls
        .iter()
        .copied()
        .filter(|call| !named.contains(call))
        .collect();
    assert!(
        left_out.is_empty(),
        "the service page's call table leaves out {left_out:?}"
    );
    // The other way: the table of calls names no call that is gone.
    assert!(
        named.len() >= CALLS,
        "the service page's call table names {} calls by this walk",
        named.len()
    );
    let gone: Vec<&str> = named
        .iter()
        .copied()
        .filter(|name| !calls.contains(name))
        .collect();
    assert!(
        gone.is_empty(),
        "the service page's call table names {gone:?}, which the contract does not hold"
    );
}

#[test]
fn the_embedding_page_names_every_cargo_feature_of_the_manifest() {
    let page = fs::read_to_string(embedding()).expect("the embedding page is readable");
    let entries = feature_entries();
    // `default` is the table's own word: it names what a plain build takes.
    let declared: Vec<&(&str, Vec<&str>)> = entries
        .iter()
        .filter(|(name, _)| *name != "default")
        .collect();
    assert!(
        declared.len() >= FEATURES,
        "the manifest declares {} features by this walk",
        declared.len()
    );
    // A feature's row defines it: its name alone in the first cell, and in
    // the third the features of the crate it turns on, and no other word.
    let mut lines = page
        .lines()
        .skip_while(|line| !line.starts_with("| Feature | What it adds | It enables |"));
    let mut faults = Vec::new();
    // The line under the head rules the table: without it none is shown.
    if !lines.nth(1).is_some_and(|line| line.starts_with("|---")) {
        faults.push("the features' table has no ruled line under its head".to_owned());
    }
    let mut rows: Vec<(&str, Vec<&str>)> = Vec::new();
    // A row may stand behind blanks. A bar that a cell escapes is no end
    // of a cell on the page, and this walk would read it as one.
    for row in lines
        .map(str::trim_start)
        .take_while(|line| line.starts_with('|'))
    {
        if row.contains("\\|") {
            faults.push(format!(
                "a row escapes a bar, which this walk reads as the end of a cell: {row}"
            ));
        }
        let name = spans(row, 1).next().unwrap_or_default();
        let enables: Vec<&str> = spans(row, 3).collect();
        let listed: Vec<String> = enables.iter().map(|on| format!("`{on}`")).collect();
        let mut cells = row.split('|').map(str::trim);
        let (first, third) = (cells.nth(1), cells.nth(1));
        let alone = first == Some(format!("`{name}`").as_str())
            && third == Some(listed.join(", ").as_str());
        if !alone {
            faults.push(format!(
                "a row holds one feature's name, and the names it enables alone: {row}"
            ));
        }
        if rows.iter().any(|(other, _)| *other == name) {
            faults.push(format!("the table has two rows for `{name}`"));
        }
        rows.push((name, enables));
    }
    for (name, words) in &declared {
        // What a feature turns on of the crate: the words of its list that
        // are features themselves, `default` among them. A dependency's
        // name is none.
        let mut on: Vec<&str> = words
            .iter()
            .copied()
            .filter(|word| entries.iter().any(|(other, _)| other == word))
            .collect();
        on.sort_unstable();
        match rows.iter().find(|(row, _)| row == name) {
            None => faults.push(format!("the table has no row for `{name}`")),
            Some((_, enables)) => {
                let mut enables = enables.clone();
                enables.sort_unstable();
                if enables != on {
                    faults.push(format!(
                        "the row of `{name}` says it enables {enables:?}, and the manifest says {on:?}"
                    ));
                }
            }
        }
    }
    // The other way: a row names no feature that is gone.
    for (row, _) in &rows {
        if !declared.iter().any(|(name, _)| name == row) {
            faults.push(format!(
                "the table names `{row}`, which the manifest does not declare"
            ));
        }
    }
    // The default build's features, in the page's one sentence of them.
    let default: Vec<&str> = entries
        .iter()
        .filter(|(name, _)| *name == "default")
        .flat_map(|(_, words)| words.iter().copied())
        .collect();
    let sentence = format!("The crate defaults to `{}`.", default.join("` and `"));
    if !page.contains(&sentence) {
        faults.push(format!("the page does not say: {sentence}"));
    }
    assert!(
        faults.is_empty(),
        "the embedding page's Cargo features are not the manifest's:\n{}",
        faults.join("\n")
    );
}

/// A build of the gateway's side holds no part of the controller. Through
/// every feature it names, `follower` turns on neither `controller` nor a
/// package of the server. So a gateway that follows a controller links no
/// listener by it. `client` turns on both, as it did before `follower`
/// stood: a host that names `client` builds what it built.
///
/// No gate of the crate's own files names `client`. A gateway names
/// `follower`, and its test build names `controller` beside it. Neither
/// names `client`, so neither builds what stands behind such a gate,
/// though both of its parts are on.
#[test]
fn the_follower_feature_turns_on_no_part_of_the_controller() {
    let entries = feature_entries();
    let listed = |name: &str| {
        entries
            .iter()
            .find(|(feature, _)| *feature == name)
            .map_or(&[][..], |(_, words)| words.as_slice())
    };
    // Every word `follower` turns on, through the features it names.
    let mut waiting = vec!["follower"];
    let mut on: Vec<&str> = Vec::new();
    while let Some(feature) = waiting.pop() {
        for &word in listed(feature) {
            if !on.contains(&word) {
                on.push(word);
                waiting.push(word);
            }
        }
    }
    assert!(
        on.contains(&"protocol") && on.contains(&"dep:tonic"),
        "the walk under `follower` lost the shape of the manifest: {on:?}"
    );
    assert!(
        !on.contains(&"controller"),
        "`follower` turns `controller` on: {on:?}"
    );
    assert_eq!(
        listed("client"),
        ["follower", "controller"],
        "`client` no longer turns on `follower` and `controller` alone"
    );
    // Three packages of the server: the admin endpoints' framework, the
    // command line and the gRPC health service. `controller` names each,
    // and nothing under `follower` does.
    for package in ["dep:axum", "dep:clap", "dep:tonic-health"] {
        assert!(
            listed("controller").contains(&package),
            "`controller` no longer names {package}: this case reads another package of the server"
        );
        assert!(
            !on.contains(&package),
            "a feature under `follower` names {package}, a package of the server: {on:?}"
        );
    }
    // The gate's text is joined here, so this file holds no such gate.
    let gate = ["feature = \"", "client\""].concat();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for folder in ["src", "tests", "benches"] {
        assert!(
            !held_under(&root.join(folder), &gate),
            "a gate under {folder}/ names `client`, which no build of the gateway names"
        );
    }
}

/// A count as a page writes it: its thousands parted by commas.
fn grouped(count: usize) -> String {
    let digits = count.to_string();
    let mut written = String::new();
    for (at, digit) in digits.chars().enumerate() {
        if at > 0 && (digits.len() - at).is_multiple_of(3) {
            written.push(',');
        }
        written.push(digit);
    }
    written
}

#[test]
fn the_worker_rows_page_states_the_bounds_of_its_table_as_the_crate_holds_them() {
    let page = fs::read_to_string(worker_rows()).expect("the worker rows' page is readable");
    // The bounds' table whole, written from the constants a registration is
    // held to and closed by a blank line. A bound that moves fails its row
    // here. So does a table that loses its ruled line or a row, or gains
    // a row, and a second table whose header line reads the same.
    let table = [
        "| Fact | Bound |".to_owned(),
        "|---|---|".to_owned(),
        format!("| The URL | {} bytes |", grouped(WorkerFacts::URL_BYTES)),
        format!(
            "| The runtime, the zone, a model id | {} bytes each |",
            grouped(WorkerFacts::NAME_BYTES)
        ),
        format!(
            "| The labels | {} of them, a key of {} bytes, a value of {} |",
            grouped(WorkerFacts::LABELS),
            grouped(WorkerFacts::LABEL_KEY_BYTES),
            grouped(WorkerFacts::LABEL_VALUE_BYTES)
        ),
        format!(
            "| The row as a whole | {} bytes |",
            grouped(WorkerFacts::ROW_BYTES)
        ),
        String::new(),
    ];
    let lines: Vec<&str> = page.lines().collect();
    let stands = lines
        .windows(table.len())
        .filter(|held| held.iter().zip(&table).all(|(line, row)| line == row))
        .count();
    let headers = lines.iter().filter(|line| **line == table[0]).count();
    let mut lost = Vec::new();
    if stands != 1 || headers != 1 {
        lost.push(format!(
            "the bounds' table, which stands {stands} times under {headers} headers as these lines:\n{}",
            table.join("\n")
        ));
    }
    // The weights a row is charged by the store's measure: each text whole,
    // at the end of a list item, which is read with the lines that continue
    // it. A number, a unit or a condition that moves fails it.
    let weights = [
        format!(
            "Its numbers weigh {} bytes, and each text it counts weighs its bytes and {} more.",
            grouped(WorkerFacts::NUMBERS),
            grouped(WorkerFacts::FRAME)
        ),
        format!(
            "- Such a row weighs {} bytes more where its worker states a fact for a request's \
             hard demands, and {} more where it takes images. It weighs {} more where its \
             encode offer states anything. A priority other than zero weighs {} more, and a \
             drain window {}.",
            grouped(WorkerFacts::DEMAND_FACTS),
            grouped(WorkerFacts::VISION),
            grouped(WorkerFacts::ENCODE),
            grouped(WorkerFacts::PRIORITY),
            grouped(WorkerFacts::DRAIN_WINDOW)
        ),
        format!(
            "- A row that states the HTTP version its worker answered weighs {} bytes more.",
            grouped(WorkerFacts::HTTP_VERSION)
        ),
    ];
    let items: Vec<String> = prose(&page)
        .into_iter()
        .filter(|read| read.item)
        .map(|read| format!("- {}", read.text))
        .collect();
    lost.extend(
        weights
            .into_iter()
            .filter(|said| !items.iter().any(|item| item.ends_with(said.as_str()))),
    );
    assert!(
        lost.is_empty(),
        "the worker rows' page does not state, as the crate holds them:\n{}",
        lost.join("\n")
    );
    // The writing itself, on short counts.
    assert_eq!(
        [
            grouped(0),
            grouped(5),
            grouped(128),
            grouped(2_048),
            grouped(16_384),
            grouped(1_000_000)
        ],
        ["0", "5", "128", "2,048", "16,384", "1,000,000"],
        "a count's thousands"
    );
}

/// The stage table's source.
fn stage_table() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stages/registry.rs")
}

/// The stage table's registration calls, read off its source: each `pub fn`
/// whose line holds the text `(&mut self,` or `(&mut self)`, or ends at a
/// parenthesis ahead of a line that begins `&mut self,` or `&mut self)`,
/// in a block that the line `impl StageRegistry {` opens. The source is
/// read by its lines as the formatter leaves them, by their text alone. So
/// a call an attribute turns off, one a macro writes and one in a block
/// opened by other words are not told apart, and a call that takes the
/// table by value is no registration call here.
fn registration_calls(source: &str) -> Vec<String> {
    let mut calls = Vec::new();
    let mut inside = false;
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        match line {
            "impl StageRegistry {" => inside = true,
            "}" => inside = false,
            _ => {}
        }
        let Some(signature) = line.strip_prefix("    pub fn ").filter(|_| inside) else {
            continue;
        };
        // The receiver is the first parameter: behind the parenthesis that
        // opens the parameters, or on the next line where the signature
        // breaks there.
        let own = signature.contains("(&mut self,") || signature.contains("(&mut self)");
        let next = lines.peek().copied().unwrap_or("").trim_start();
        let broken = signature.ends_with('(')
            && (next.starts_with("&mut self,") || next.starts_with("&mut self)"));
        if own || broken {
            let name = signature.split(['<', '(']).next().unwrap_or(signature);
            calls.push(name.to_owned());
        }
    }
    calls
}

#[test]
fn the_extending_page_names_each_registration_call_of_the_stage_table() {
    let page = fs::read_to_string(extending()).expect("the extending page is readable");
    let source = fs::read_to_string(stage_table()).expect("the stage table's source is readable");
    let calls = registration_calls(&source);
    assert!(
        !calls.is_empty(),
        "the stage table's source shows no registration call"
    );
    let mut faults = Vec::new();
    // The table of calls, outside any fenced block: a row a call. Its
    // first cell, as `row_cells` reads the row, holds the call's name alone
    // in a code span, and each of its three cells holds something. A line
    // is read less the blanks at its two ends, as the prose case reads one.
    let mut fenced = false;
    let mut lines = page
        .lines()
        .filter(|line| {
            if fence(line).is_some() {
                fenced = !fenced;
                return false;
            }
            !fenced
        })
        .map(str::trim)
        .skip_while(|line| *line != "| Call | It registers | Its entry in a spec |");
    if lines.nth(1) != Some("|---|---|---|") {
        faults.push("the table of calls has no header with its ruled line".to_owned());
    }
    let rows: Vec<Vec<String>> = lines
        .take_while(|line| line.starts_with('|'))
        .map(row_cells)
        .collect();
    for row in &rows {
        let cell = row.first().map_or("", String::as_str);
        let name = cell
            .strip_prefix('`')
            .and_then(|cell| cell.strip_suffix('`'));
        match name {
            Some(name) if calls.iter().any(|call| call == name) => {}
            Some(name) => faults.push(format!(
                "the page names `{name}`, a call the stage table does not hold"
            )),
            None => faults.push(format!(
                "the row of {cell:?} names its call outside a code span"
            )),
        }
        if row.len() != 3 || row.iter().any(String::is_empty) {
            faults.push(format!("the row of {cell:?} does not fill its three cells"));
        }
    }
    for call in &calls {
        let span = format!("`{call}`");
        let named = rows.iter().filter(|row| row.first() == Some(&span)).count();
        if named != 1 {
            faults.push(format!(
                "the stage table's `{call}` has {named} rows on the page"
            ));
        }
    }
    assert!(
        faults.is_empty(),
        "the extending page's registration calls are not the stage table's:\n{}",
        faults.join("\n")
    );
}

#[test]
fn the_page_names_every_series_the_controller_exports() {
    let page = fs::read_to_string(metrics()).expect("the metrics page is readable");
    let series = series();
    assert!(
        series.len() >= SERIES,
        "the metrics module declares {} series by this walk",
        series.len()
    );
    // Each series has a row of the table of series: a name that stands
    // elsewhere on the page is no row.
    let named = table(&page, "| Metric | What it measures |", 1);
    let left_out: Vec<&str> = series
        .iter()
        .copied()
        .filter(|name| !named.contains(name))
        .collect();
    assert!(
        left_out.is_empty(),
        "the metrics page's table leaves out {left_out:?}"
    );
    // The other way: the table of series names none that is gone.
    assert!(
        named.len() >= SERIES,
        "the metrics page's table names {} series by this walk",
        named.len()
    );
    let gone: Vec<&str> = named
        .iter()
        .copied()
        .filter(|name| !series.contains(name))
        .collect();
    assert!(
        gone.is_empty(),
        "the metrics page's table names {gone:?}, which the metrics module does not declare"
    );
}

/// One paragraph or one list item of a page's prose.
struct Prose {
    /// The line of the page it starts on, the first line being 1.
    line: usize,
    /// Whether it is a list item. A paragraph otherwise.
    item: bool,
    text: String,
}

/// The text of a list item where `line` starts one: what stands behind a
/// dash, a star or a number and its full stop.
fn item(line: &str) -> Option<&str> {
    let numbered = line.trim_start_matches(|c: char| c.is_ascii_digit());
    if numbered.len() < line.len() {
        return numbered.strip_prefix(". ");
    }
    line.strip_prefix("- ").or_else(|| line.strip_prefix("* "))
}

/// The language a fence line names, where `line` is one: what stands behind
/// its three backticks, nothing on the line that closes a block. Each walk
/// of a page's text reads a fence line by this.
fn fence(line: &str) -> Option<&str> {
    line.trim().strip_prefix("```").map(str::trim)
}

/// Whether a trimmed line outside a fenced block is no prose: an empty
/// line, a heading, a table's row or a mark.
fn no_prose(line: &str) -> bool {
    line.is_empty() || line.starts_with('#') || line.starts_with('|') || line.starts_with("<!--")
}

/// The page's prose: its paragraphs and its list items, in its order. A
/// fenced block, a table's row, a heading and a mark are no prose. A list
/// item is read by itself, with the lines that continue it.
fn prose(page: &str) -> Vec<Prose> {
    let mut read: Vec<Prose> = Vec::new();
    let mut open: Option<Prose> = None;
    let mut fenced = false;
    for (at, line) in page.lines().enumerate() {
        let fence = fence(line).is_some();
        let line = line.trim();
        if fence {
            fenced = !fenced;
        }
        if fenced || fence || no_prose(line) {
            read.extend(open.take());
        } else if let Some(text) = item(line) {
            read.extend(open.replace(Prose {
                line: at + 1,
                item: true,
                text: text.to_owned(),
            }));
        } else if let Some(prose) = &mut open {
            prose.text.push(' ');
            prose.text.push_str(line);
        } else {
            open = Some(Prose {
                line: at + 1,
                item: false,
                text: line.to_owned(),
            });
        }
    }
    read.extend(open);
    read
}

/// A text as its reader counts it: a code span is one word, a link reads
/// as its text alone, and the marks of emphasis are dropped.
fn plain(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut rest = text.chars().peekable();
    while let Some(c) = rest.next() {
        match c {
            '`' => {
                rest.by_ref().find(|c| *c == '`');
                plain.push_str(" CODE ");
            }
            ']' if rest.peek() == Some(&'(') => {
                rest.by_ref().find(|c| *c == ')');
            }
            '[' | ']' | '*' | '_' => {}
            c => plain.push(c),
        }
    }
    plain
}

/// Whether `word` counts as a word: it holds a letter or a digit.
fn counts(word: &str) -> bool {
    word.contains(|c: char| c.is_ascii_alphanumeric())
}

/// The words of each sentence of a plain text. A sentence ends at a full
/// stop, a question mark or an exclamation mark, where a capital or a digit
/// starts the next word. Nothing else ends one. A lone word is a label and
/// no sentence: the bold word that opens a list item is one.
fn sentences(plain: &str) -> Vec<usize> {
    let mut sentences = Vec::new();
    let (mut tokens, mut words) = (0, 0);
    let mut rest = plain.split_whitespace().peekable();
    while let Some(token) = rest.next() {
        tokens += 1;
        words += usize::from(counts(token));
        let ends = token
            .trim_end_matches(['"', '\'', ')'])
            .ends_with(['.', '!', '?']);
        let begins = rest.peek().is_none_or(|next| {
            next.trim_start_matches(['"', '\'', '('])
                .starts_with(|c: char| c.is_ascii_uppercase() || c.is_ascii_digit())
        });
        if rest.peek().is_none() || (ends && begins) {
            if tokens > 1 {
                sentences.push(words);
            }
            (tokens, words) = (0, 0);
        }
    }
    sentences
}

/// The rows of a page's prose that hold more than one sentence, each with
/// its line. A row is one source line of a paragraph or of a list item.
fn crowded_rows(page: &str) -> Vec<String> {
    let mut crowded = Vec::new();
    let mut fenced = false;
    for (at, line) in page.lines().enumerate() {
        let fence = fence(line).is_some();
        let line = line.trim();
        if fence {
            fenced = !fenced;
        }
        if fenced || fence || no_prose(line) {
            continue;
        }
        let held = sentences(&plain(item(line).unwrap_or(line))).len();
        if held > 1 {
            crowded.push(format!("line {}: a row of {held} sentences", at + 1));
        }
    }
    crowded
}

/// The filler words a plain text holds, each as a whole word.
fn fillers(plain: &str) -> Vec<&'static str> {
    let lowered = plain.to_ascii_lowercase();
    let held: Vec<&str> = lowered
        .split(|c: char| !c.is_ascii_alphabetic() && c != '-')
        .collect();
    FILLER
        .into_iter()
        .filter(|filler| held.contains(filler))
        .collect()
}

/// One row of a table as its cells, the bars at its two ends apart. A bar
/// behind a backslash is the cell's own.
fn row_cells(row: &str) -> Vec<String> {
    cells_between(row.trim().trim_matches('|'))
}

/// The cells of the text between a row's two end bars. A bar behind a
/// backslash is the cell's own.
fn cells_between(inner: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut held = String::new();
    for part in inner.split('|') {
        held.push_str(part);
        if part.ends_with('\\') {
            held.push('|');
        } else {
            cells.push(mem::take(&mut held).trim().to_owned());
        }
    }
    cells
}

/// Whether `row` is the row of dashes under a table's heading row.
fn rule_row(row: &str) -> bool {
    row.chars().all(|c| matches!(c, '|' | ':' | '-' | ' '))
}

/// The faults of a page's fences, each with its line. The fence that opens a
/// block names its language and the one that closes it is bare. So a lost
/// fence shows where a count of the fence lines would not: two lost fences
/// leave an even count. Behind a block left open the walks of the prose and
/// of the tables read nothing, to the page's end.
fn fence_faults(page: &str) -> Vec<String> {
    let mut faults = Vec::new();
    let mut fenced = false;
    for (at, line) in page.lines().enumerate() {
        let Some(language) = fence(line) else {
            continue;
        };
        let line = at + 1;
        match (fenced, language.is_empty()) {
            // The fence that closed the block above is lost, and this line
            // opens the next block.
            (true, false) => faults.push(format!(
                "line {line}: a fenced block opens inside another: the fence that closes the one above is lost"
            )),
            (false, true) => {
                faults.push(format!("line {line}: a fenced block names no language"));
                fenced = true;
            }
            (false, false) => fenced = true,
            (true, true) => fenced = false,
        }
    }
    if fenced {
        faults.push("a fenced block is left open: the prose behind it is read as code".to_owned());
    }
    faults
}

/// What a page holds over the bounds of a short page, each with its line:
/// its sentences, its paragraphs and its list items, the cells of its
/// tables, the filler words of each and of its headings, and the faults of
/// its fences.
fn over_bounds(page: &str) -> Vec<String> {
    let mut over = fence_faults(page);
    for Prose { line, item, text } in prose(page) {
        let plain = plain(&text);
        let sentences = sentences(&plain);
        let words = plain.split_whitespace().filter(|word| counts(word)).count();
        for long in sentences.iter().filter(|words| **words > SENTENCE_WORDS) {
            over.push(format!(
                "line {line}: a sentence of {long} words (at most {SENTENCE_WORDS})"
            ));
        }
        if item && words > ITEM_WORDS {
            over.push(format!(
                "line {line}: a list item of {words} words (at most {ITEM_WORDS})"
            ));
        }
        if !item && (words > PARAGRAPH_WORDS || sentences.len() > PARAGRAPH_SENTENCES) {
            over.push(format!(
                "line {line}: a paragraph of {words} words in {} sentences (at most {PARAGRAPH_WORDS} and {PARAGRAPH_SENTENCES})",
                sentences.len()
            ));
        }
        for filler in fillers(&plain) {
            over.push(format!("line {line}: the filler word `{filler}`"));
        }
    }
    let mut fenced = false;
    for (at, row) in page.lines().enumerate() {
        let line = at + 1;
        if fence(row).is_some() {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let row = row.trim();
        if row.starts_with('#') {
            let plain = plain(row);
            let words = plain.split_whitespace().filter(|word| counts(word)).count();
            if words > SENTENCE_WORDS {
                over.push(format!(
                    "line {line}: a heading of {words} words (at most {SENTENCE_WORDS})"
                ));
            }
            for filler in fillers(&plain) {
                over.push(format!(
                    "line {line}: the filler word `{filler}` in a heading"
                ));
            }
        } else if row.starts_with('|') && !rule_row(row) {
            for cell in row_cells(row) {
                let plain = plain(&cell);
                let words = plain.split_whitespace().filter(|word| counts(word)).count();
                if words > CELL_WORDS {
                    over.push(format!(
                        "line {line}: a table cell of {words} words (at most {CELL_WORDS})"
                    ));
                }
                for filler in fillers(&plain) {
                    over.push(format!(
                        "line {line}: the filler word `{filler}` in a table cell"
                    ));
                }
            }
        }
    }
    over
}

#[test]
fn the_readmes_prose_stays_inside_the_bounds_a_person_reads_with_ease() {
    let page = fs::read_to_string(readme()).expect("the README is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the README is the page a person reads first, and it is over its bounds:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_policy_spec_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(policy_spec()).expect("the policy spec's page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the policy spec's page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_stages_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(stages()).expect("the stages' page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the stages' page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_service_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(service()).expect("the service's page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the service's page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_embedding_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(embedding()).expect("the embedding page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the embedding page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_worker_rows_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(worker_rows()).expect("the worker rows' page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the worker rows' page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_extending_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(extending()).expect("the extending page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the extending page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_guarantees_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(guarantees()).expect("the guarantees page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the guarantees page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_metrics_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(metrics()).expect("the metrics page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the metrics page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_presets_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(presets()).expect("the presets' page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the presets' page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_benchmarks_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(benchmarks()).expect("the benchmarks page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the benchmarks page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_try_it_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(try_it()).expect("the try-it page is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the try-it page is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_decision_pages_prose_stays_inside_the_same_bounds() {
    let page = fs::read_to_string(how_a_decision_works())
        .expect("the page of how a decision works is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the page of how a decision works is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

#[test]
fn the_in_gateway_pages_prose_stays_inside_the_same_bounds() {
    let page =
        fs::read_to_string(in_gateway()).expect("the page of running in the gateway is readable");
    let over = over_bounds(&page);
    assert!(
        over.is_empty(),
        "the page of running in the gateway is held to the README's bounds, and it is over them:\n{}",
        over.join("\n")
    );
}

/// Each page the folder gained stays inside the README's bounds. The walk
/// finds one such page at the least: a walk that finds none has lost the
/// folder.
#[test]
fn each_gained_pages_prose_stays_inside_the_same_bounds() {
    let gained = gained();
    assert!(
        !gained.is_empty(),
        "the walk of the docs folder finds no page beside the named ones"
    );
    for (name, path, _) in gained {
        let page = fs::read_to_string(path).expect("a gained page is readable");
        let over = over_bounds(&page);
        assert!(
            over.is_empty(),
            "the page {name} is held to the README's bounds, and it is over them:\n{}",
            over.join("\n")
        );
    }
}

/// A sentence of `words` words: a capital first and a full stop last.
fn sentence(words: usize) -> String {
    let mut sentence = String::from("One");
    for _ in 1..words {
        sentence.push_str(" word");
    }
    sentence.push('.');
    sentence
}

/// `count` sentences of `words` words each, a space between two.
fn sentences_of(count: usize, words: usize) -> String {
    vec![sentence(words); count].join(" ")
}

/// The walk has inputs of its own that must fail: a text over each bound is
/// refused in one line, and a text that stands at a bound is passed. A bound
/// that moved, or a walk that reads past a kind of text, turns this red
/// whatever the pages hold.
#[test]
fn the_bounds_refuse_a_text_over_each_of_them() {
    let chain = format!(
        "{}; {}; {}.",
        sentence(11).trim_end_matches('.'),
        sentence(10).trim_end_matches('.').to_lowercase(),
        sentence(10).trim_end_matches('.').to_lowercase()
    );
    let texts: [(&str, String, Option<&str>); 16] = [
        ("a sentence at the bound", sentence(30), None),
        (
            "a sentence over the bound",
            sentence(31),
            Some("a sentence of 31 words"),
        ),
        (
            "a chain joined by semicolons",
            chain,
            Some("a sentence of 31 words"),
        ),
        ("five sentences", sentences_of(5, 2), None),
        ("six sentences", sentences_of(6, 2), Some("in 6 sentences")),
        ("a paragraph at the bound", sentences_of(4, 25), None),
        (
            "a paragraph over the bound",
            sentences_of(4, 26),
            Some("a paragraph of 104 words"),
        ),
        (
            "a list item over the bound",
            format!("- {}", sentences_of(3, 17)),
            Some("a list item of 51 words"),
        ),
        (
            "a filler word",
            "This page simply works.".to_owned(),
            Some("the filler word `simply`"),
        ),
        (
            "a table cell at the bound",
            format!("| A name | {} |", sentence(30)),
            None,
        ),
        (
            "a table cell over the bound",
            format!("| A name | {} |", sentence(31)),
            Some("a table cell of 31 words"),
        ),
        (
            "a heading over the bound",
            format!("## {}", sentence(31).trim_end_matches('.')),
            Some("a heading of 31 words"),
        ),
        (
            "a filler word in a heading",
            "## A seamless heading".to_owned(),
            Some("the filler word `seamless` in a heading"),
        ),
        (
            "a fenced block left open",
            format!("```sh\ncargo build\n\n{}", sentence(31)),
            Some("a fenced block is left open"),
        ),
        (
            "a block opened inside another",
            "```sh\ncargo build\n\n```sh\ncargo test\n```".to_owned(),
            Some("line 4: a fenced block opens inside another"),
        ),
        (
            "a block that names no language",
            "```\ncargo build\n```".to_owned(),
            Some("line 1: a fenced block names no language"),
        ),
    ];
    for (what, text, said) in texts {
        let over = over_bounds(&text);
        match said {
            None => assert!(
                over.is_empty(),
                "{what}: the walk refuses a text inside the bounds: {over:?}"
            ),
            Some(said) => assert!(
                over.len() == 1 && over.iter().all(|line| line.contains(said)),
                "{what}: the walk says {over:?}, and one line that holds {said:?} is due"
            ),
        }
    }
    // Two lost fences leave an even count of fence lines. The second block's
    // fence still shows the loss of the first one's, and the page's end the
    // loss of its own.
    let two_lost = over_bounds("```sh\ncargo build\n\n```sh\ncargo test\n");
    assert!(
        two_lost.len() == 2
            && two_lost[0].contains("line 4: a fenced block opens inside another")
            && two_lost[1].contains("a fenced block is left open"),
        "two lost fences: the walk says {two_lost:?}"
    );
    assert_eq!(
        row_cells("| `on\\|off` | a bar of its own |"),
        ["`on\\|off`", "a bar of its own"],
        "a bar behind a backslash is the cell's own"
    );
}

/// Each page of the crate holds one sentence a source row, so two changes
/// to a paragraph meet only in a sentence both turn. The walk is held to
/// short texts of its own first.
#[test]
fn each_row_of_a_pages_prose_holds_one_sentence() {
    assert_eq!(
        crowded_rows("One row. It holds two.\n\n- An item's row. It holds two.\n"),
        [
            "line 1: a row of 2 sentences",
            "line 3: a row of 2 sentences"
        ],
        "two sentences on a row"
    );
    assert_eq!(
        crowded_rows("- A link reads as its text. [`best`](stages.md#best) has the rule.\n"),
        ["line 1: a row of 2 sentences"],
        "a code span in a link's text starts a sentence"
    );
    let laid = crowded_rows(
        "One row.\nIt holds one.\n\n- An item's row.\n  It holds one.\n\n```text\nA block. It is no prose.\n```\n\n| A cell. It is no prose. |\n",
    );
    assert!(
        laid.is_empty(),
        "a sentence a row, and what is no prose: {laid:?}"
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut pages = vec![readme(), reference()];
    let docs = fs::read_dir(root.join("docs")).expect("the docs folder is readable");
    for entry in docs {
        let path = entry.expect("a docs entry is readable").path();
        if path.extension().is_some_and(|kind| kind == "md") {
            pages.push(path);
        }
    }
    pages.sort();
    let mut crowded = Vec::new();
    for path in pages {
        let page = fs::read_to_string(&path).expect("a page of the crate is readable");
        let name = path.strip_prefix(root).unwrap_or(&path).display();
        crowded.extend(
            crowded_rows(&page)
                .into_iter()
                .map(|row| format!("{name}: {row}")),
        );
    }
    assert!(
        crowded.is_empty(),
        "a row of a page's prose holds one sentence: end the row where the sentence ends:\n{}",
        crowded.join("\n")
    );
}

/// The anchors of a page's headings, as the forge makes them: the heading
/// in lower case, its marks dropped, a dash for each space, and a number
/// behind a name that stands again.
fn anchors(page: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    let mut anchors: Vec<String> = Vec::new();
    let mut fenced = false;
    for line in page.lines() {
        if fence(line).is_some() {
            fenced = !fenced;
            continue;
        }
        if fenced || !line.starts_with('#') {
            continue;
        }
        let name: String = line
            .trim_start_matches('#')
            .trim()
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '_'))
            .map(|c| if c == ' ' { '-' } else { c })
            .collect();
        let again = names.iter().filter(|held| **held == name).count();
        anchors.push(if again == 0 {
            name.clone()
        } else {
            format!("{name}-{again}")
        });
        names.push(name);
    }
    anchors
}

/// The targets of a page's links, each with its line: what stands between
/// `](` and the next `)`, outside the fenced blocks and the code spans.
fn links(page: &str) -> Vec<(usize, String)> {
    let mut links = Vec::new();
    let mut fenced = false;
    for (at, line) in page.lines().enumerate() {
        if fence(line).is_some() {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        // A code span is no text: every second part of a line cut at its
        // backticks.
        let text = line.split('`').step_by(2).collect::<Vec<_>>().join(" ");
        links.extend(
            text.split("](")
                .skip(1)
                .filter_map(|rest| rest.split(')').next())
                .map(|target| (at + 1, target.to_owned())),
        );
    }
    links
}

/// The links of the page at `path` that lead nowhere, each with its line: a
/// path the checkout does not hold, or a heading its page does not hold. A
/// link to another site is not followed.
fn dead_links(path: &Path) -> Vec<String> {
    let Ok(page) = fs::read_to_string(path) else {
        return vec![format!("{}: the page is not readable", path.display())];
    };
    let mut dead = Vec::new();
    for (line, target) in links(&page) {
        if target.contains("://") || target.starts_with("mailto:") {
            continue;
        }
        let (file, heading) = match target.split_once('#') {
            Some((file, heading)) => (file, Some(heading)),
            None => (target.as_str(), None),
        };
        let to = match path.parent() {
            Some(folder) if !file.is_empty() => folder.join(file),
            _ => path.to_path_buf(),
        };
        if !to.exists() {
            dead.push(format!(
                "line {line}: {target}: the checkout holds no such path"
            ));
            continue;
        }
        let Some(heading) = heading else { continue };
        if to.extension().is_none_or(|extension| extension != "md") {
            continue;
        }
        let held = fs::read_to_string(&to)
            .map(|page| anchors(&page))
            .unwrap_or_default();
        if !held.iter().any(|anchor| anchor == heading) {
            dead.push(format!(
                "line {line}: {target}: the page holds no such heading"
            ));
        }
    }
    dead
}

#[test]
fn every_link_of_a_page_resolves_heading_and_all() {
    for (name, path, _) in pages() {
        let dead = dead_links(&path);
        assert!(
            dead.is_empty(),
            "the {name} holds links that lead nowhere:\n{}",
            dead.join("\n")
        );
    }
    // The reading itself, on short texts: a heading's anchor and a link's
    // target are what the forge makes of them.
    assert_eq!(
        anchors("# One\n## Two words\n```\n# no heading\n```\n## Two words\n### 9.3 The `options` **[partly]**"),
        ["one", "two-words", "two-words-1", "93-the-options-partly"],
        "a heading's anchor"
    );
    assert_eq!(
        links("See [one](a.md#b) and `[code](c.md)`.\n```\n[fenced](d.md)\n```\n[two](#e)"),
        [(1, "a.md#b".to_owned()), (5, "#e".to_owned())],
        "a link's target"
    );
}

/// The commands a page shows: the lines of its `sh` blocks, a line that ends
/// with a backslash joined to the next.
fn commands(page: &str) -> Vec<String> {
    blocks(page)
        .iter()
        .filter(|block| block.language == "sh")
        .flat_map(|block| {
            let joined = block.body.replace("\\\n", " ");
            let lines: Vec<String> = joined.lines().map(str::to_owned).collect();
            lines
        })
        .filter(|line| !line.trim().is_empty())
        .collect()
}

/// Whether a file under `folder` holds `text`: its files and those of its
/// folders are read.
fn held_under(folder: &Path, text: &str) -> bool {
    let Ok(entries) = fs::read_dir(folder) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        if path.is_dir() {
            held_under(&path, text)
        } else {
            fs::read_to_string(&path).is_ok_and(|file| file.contains(text))
        }
    })
}

/// What a command names that the checkout does not hold. A cargo command
/// names this package, features and an example of its manifest, and a unit
/// test of the library. A command of the standalone binary names flags
/// its command line declares. A command of another kind is a fault too: the
/// case reads it once it is taught to.
fn command_faults(command: &str) -> Vec<String> {
    let manifest = include_str!("../Cargo.toml");
    let package = env!("CARGO_PKG_NAME");
    let words: Vec<&str> = command.split_whitespace().collect();
    let value = |flag: &str| {
        let at = words.iter().position(|word| *word == flag)?;
        words.get(at + 1).copied()
    };
    let mut faults = Vec::new();
    let first = words.first().copied().unwrap_or_default();
    if first == "cargo" {
        if value("-p") != Some(package) {
            faults.push(format!(
                "`{command}`: it names another package than {package}"
            ));
        }
        for feature in value("--features")
            .into_iter()
            .flat_map(|list| list.split(','))
        {
            if !manifest
                .lines()
                .any(|line| line.starts_with(&format!("{feature} = [")))
            {
                faults.push(format!(
                    "`{command}`: the manifest declares no feature {feature}"
                ));
            }
        }
        if let Some(example) = value("--example") {
            if !manifest.contains(&format!("[[example]]\nname = \"{example}\"")) {
                faults.push(format!(
                    "`{command}`: the manifest declares no example {example}"
                ));
            }
        }
        // A test command's last word is the test's name, where a flag
        // that takes a value does not stand before it.
        let takes_value = ["-p", "--features", "--example", "--test"];
        let name = match words.as_slice() {
            [_, "test", .., before, last]
                if !last.starts_with('-') && !takes_value.contains(before) =>
            {
                Some(*last)
            }
            _ => None,
        };
        if let Some(name) = name {
            // The library's unit tests stand under `tests/unit`.
            let unit_tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/unit");
            if !held_under(&unit_tests, &format!("fn {name}(")) {
                faults.push(format!(
                    "`{command}`: the library's unit tests hold no test {name}"
                ));
            }
        }
    } else if first.rsplit('/').next() == Some(package) {
        if !manifest.contains(&format!("[[bin]]\nname = \"{package}\"")) {
            faults.push(format!(
                "`{command}`: the manifest declares no binary {package}"
            ));
        }
        let declared = flags();
        for flag in words.iter().filter(|word| word.starts_with("--")) {
            if !declared.iter().any(|held| held == flag) {
                faults.push(format!(
                    "`{command}`: the command line declares no flag {flag}"
                ));
            }
        }
    } else {
        faults.push(format!("`{command}`: a command this case does not read"));
    }
    faults
}

#[test]
fn every_command_of_the_readme_names_what_the_checkout_holds() {
    let page = fs::read_to_string(readme()).expect("the README is readable");
    let commands = commands(&page);
    assert_eq!(
        commands.len(),
        README_COMMANDS,
        "the README shows {README_COMMANDS} commands: a fence was lost, or a new command raises the count"
    );
    let faults: Vec<String> = commands
        .iter()
        .flat_map(|command| command_faults(command))
        .collect();
    assert!(
        faults.is_empty(),
        "the README shows commands that name what the checkout does not hold:\n{}",
        faults.join("\n")
    );
    // The reading itself, on short commands: each names one thing that is
    // gone, and is refused for it in one line.
    for (command, said) in [
        (
            "cargo test -p smg-grand-central --locked --lib a_test_that_stands_nowhere",
            "no test a_test_that_stands_nowhere",
        ),
        (
            "cargo run -p smg-grand-central --features no-such-feature --example in_process",
            "no feature no-such-feature",
        ),
        (
            "cargo run -p smg-grand-central --features in-process --example no_such_example",
            "no example no_such_example",
        ),
        (
            "cargo build --release --locked -p another-package",
            "another package",
        ),
        (
            "target/release/smg-grand-central --no-such-flag 1",
            "no flag --no-such-flag",
        ),
        ("make all", "a command this case does not read"),
    ] {
        let faults = command_faults(command);
        assert!(
            faults.len() == 1 && faults[0].contains(said),
            "`{command}`: the reading says {faults:?}, and one line that holds {said:?} is due"
        );
    }
}
