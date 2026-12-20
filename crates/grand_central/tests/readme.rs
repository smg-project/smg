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

#[path = "readme_cases/page_links.rs"]
mod page_links;

#[path = "readme_cases/prose_bounds.rs"]
mod prose_bounds;

const REFUSED: &str = "<!-- refused -->";

const PRESET: &str = "<!-- preset: ";

const README_DOCUMENTS: usize = 1;

const DOCUMENTS: usize = 2;

const PAGE_DOCUMENTS: usize = 11;

/// The documents the stages' page shows running, counted the same way.
const STAGES_DOCUMENTS: usize = 1;

/// The documents the service's page shows running: none. Its fences are commands and Rust, and
/// one named `yaml` there would be read as a document.
const SERVICE_DOCUMENTS: usize = 0;

const EMBEDDING_DOCUMENTS: usize = 0;

const WORKER_ROWS_DOCUMENTS: usize = 0;

const EXTENDING_DOCUMENTS: usize = 0;

const GUARANTEES_DOCUMENTS: usize = 0;

const METRICS_DOCUMENTS: usize = 0;

const PRESETS_DOCUMENTS: usize = 10;

const BENCHMARKS_DOCUMENTS: usize = 0;

const TRY_IT_DOCUMENTS: usize = 2;

const DECISION_DOCUMENTS: usize = 0;

const IN_GATEWAY_DOCUMENTS: usize = 0;

const DESIGN: [&str; 14] = [
    "admission-spec.md",
    "admission.md",
    "design-controller.md",
    "design-decisions.md",
    "design-document.md",
    "design-engine.md",
    "design-gateway.md",
    "design-hosts.md",
    "design-lease-and-policies.md",
    "design-proof.md",
    "design-status.md",
    "design-worker-data.md",
    "design.md",
    "rate-limit.md",
];

fn design() -> Vec<(&'static str, PathBuf)> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs");
    DESIGN
        .iter()
        .map(|name| (*name, folder.join(name)))
        .collect()
}

const SHOWS: &str = "<!-- documents: ";

const TENANTS: &str = "<!-- a host that states tenants -->";

/// The documents the pages show under that mark: the two worked examples of
/// the page of a rate limit by tenant.
const TENANT_DOCUMENTS: usize = 2;

/// The mark before a hold document. It runs under a host that holds requests, as an SMG gateway
/// does with its priority scheduler off. The stock catalog refuses it at its `scheduler.mode`.
const HOLDS: &str = "<!-- a host that holds requests -->";

const HOLD_DOCUMENTS: usize = 6;

const README_COMMANDS: usize = 1;

const REFERENCE_COMMANDS: usize = 1;

const SERVICE_COMMANDS: usize = 5;

const REFUSALS: usize = 6;

const FLAGS: usize = 55;

const PARSERS_OWN: [&str; 2] = ["--help", "--version"];

const CALLS: usize = 15;

const SERIES: usize = 22;

const FEATURES: usize = 9;

fn readme() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("README.md")
}

fn reference() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("REFERENCE.md")
}

fn policy_spec() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/policy-spec.md")
}

fn stages() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/stages.md")
}

fn reference_tables() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/reference-tables.md")
}

fn service() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/service.md")
}

fn embedding() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/embedding.md")
}

fn worker_rows() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/worker-rows.md")
}

fn extending() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/extending.md")
}

fn guarantees() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/guarantees.md")
}

fn metrics() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/metrics.md")
}

fn presets() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/presets.md")
}

fn benchmarks() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/benchmarks.md")
}

fn try_it() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/try-it.md")
}

fn how_a_decision_works() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/how-a-decision-works.md")
}

fn in_gateway() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/run-in-the-gateway.md")
}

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

fn stated(page: &str) -> usize {
    page.lines()
        .find_map(|line| line.strip_prefix(SHOWS)?.strip_suffix(" -->")?.parse().ok())
        .unwrap_or(0)
}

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

fn pages() -> Vec<(String, PathBuf, usize)> {
    let mut pages = named();
    pages.extend(gained());
    pages
}

struct Block<'a> {
    language: &'a str,
    before: &'a str,
    body: String,
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start_matches([' ', '\t']).len()
}

fn blocks(page: &str) -> Vec<Block<'_>> {
    let mut blocks = Vec::new();
    let mut before = "";
    let mut open: Option<(Block<'_>, usize)> = None;
    for line in page.lines() {
        match (open.take(), fence(line)) {
            (Some((block, _)), Some("")) => blocks.push(block),
            // A fence that names a language inside an open block is the block's text, not a new
            // block.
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

fn refusal(document: &str) -> Option<String> {
    match serde_yaml::from_str::<PolicySpec>(document) {
        Ok(spec) => spec.validate().err().map(|error| error.to_string()),
        Err(error) => Some(error.to_string()),
    }
}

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
                block.language == "yaml" && ![REFUSED, TENANTS, HOLDS].contains(&block.before)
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
    assert_eq!(stated("# A page\n\n<!-- documents: 3 -->\n"), 3, "a mark");
    assert_eq!(stated("# A page\n\n<!-- documents: -->\n"), 0, "no number");
    assert_eq!(stated("# A page\n"), 0, "no mark");
}

#[test]
fn a_document_by_tenant_runs_under_a_host_that_states_tenants() {
    let stating = StageRegistry::builtin().stating_tenants();
    let mut shown = 0;
    for (name, path, _) in pages() {
        let page = fs::read_to_string(path).expect("the page is readable");
        for block in blocks(&page) {
            if block.language != "yaml" || block.before != TENANTS {
                continue;
            }
            shown += 1;
            let words = refusal(&block.body);
            assert!(
                words.as_deref().is_some_and(|words| words.ends_with(
                    ".shared: a rate limit by tenant, under a host that states no tenant is not in this build"
                )),
                "the stock catalog on a document by tenant of the {name} says {words:?}"
            );
            let spec: PolicySpec =
                serde_yaml::from_str(&block.body).expect("a document by tenant parses");
            let refused = spec
                .validate_in(&stating, &[])
                .err()
                .map(|error| error.to_string());
            #[cfg(feature = "in-process")]
            assert_eq!(
                refused, None,
                "a document by tenant of the {name}, under a host that states each request's tenant"
            );
            #[cfg(not(feature = "in-process"))]
            assert!(
                refused.as_deref().is_some_and(|words| words.ends_with(
                    ".rate_limits: a rate limit of an admission that a binding names is not in this build"
                )),
                "a document by tenant of the {name}, in a build without the engine over worker lists, says {refused:?}"
            );
        }
    }
    assert_eq!(
        shown, TENANT_DOCUMENTS,
        "the pages show {TENANT_DOCUMENTS} documents by tenant: a mark was lost, or a new one raises the count"
    );
}

#[test]
fn a_document_that_holds_runs_under_a_host_that_holds_requests() {
    #[cfg(feature = "in-process")]
    let holding = StageRegistry::builtin().holding_requests();
    #[cfg(not(feature = "in-process"))]
    let holding = StageRegistry::builtin();
    let mut shown = 0;
    for (name, path, _) in pages() {
        let page = fs::read_to_string(path).expect("the page is readable");
        for block in blocks(&page) {
            if block.language != "yaml" || block.before != HOLDS {
                continue;
            }
            shown += 1;
            let words = refusal(&block.body);
            assert!(
                words.as_deref().is_some_and(|words| words.ends_with(
                    ".scheduler.mode: an admission in `enforce`, under a host that holds no request is not in this build"
                )),
                "the stock catalog on a document that holds of the {name} says {words:?}"
            );
            let spec: PolicySpec =
                serde_yaml::from_str(&block.body).expect("a document that holds parses");
            let refused = spec
                .validate_in(&holding, &[])
                .err()
                .map(|error| error.to_string());
            #[cfg(feature = "in-process")]
            assert_eq!(
                refused, None,
                "a document that holds of the {name}, under a host that holds requests"
            );
            #[cfg(not(feature = "in-process"))]
            assert!(
                refused.as_deref().is_some_and(|words| words.ends_with(
                    ".scheduler.mode: an admission in `enforce`, under a host that holds no request is not in this build"
                )),
                "a document that holds of the {name}, in a build without the engine over worker lists, says {refused:?}"
            );
        }
    }
    assert_eq!(
        shown, HOLD_DOCUMENTS,
        "the pages show {HOLD_DOCUMENTS} documents that hold: a mark was lost, or a new one raises the count"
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
    for (name, path) in [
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
            // A file that writes the line raises it at every change, so the page leaves it out.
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
}

fn field(line: &str) -> Option<&str> {
    let (name, _) = line.split_once(": ")?;
    (!name.is_empty() && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_')).then_some(name)
}

const COMMAND_LINE: &str = include_str!("../src/service/controller/run.rs");

fn flags() -> Vec<String> {
    [
        COMMAND_LINE,
        include_str!("../src/service/controller/workers/discovery/flags.rs"),
    ]
    .into_iter()
    .flat_map(declared)
    .collect()
}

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

fn calls() -> Vec<&'static str> {
    include_str!("../contracts/grand_central.proto")
        .lines()
        .filter_map(|line| line.trim().strip_prefix("rpc ")?.split('(').next())
        .collect()
}

fn series() -> Vec<&'static str> {
    include_str!("../src/service/controller/metrics.rs")
        .split("&str =")
        .skip(1)
        .filter_map(|rest| rest.trim_start().strip_prefix('"')?.split('"').next())
        .collect()
}

fn feature_entries() -> Vec<(&'static str, Vec<&'static str>)> {
    let manifest = include_str!("../Cargo.toml");
    let table = manifest
        .split_once("\n[features]\n")
        .map_or("", |(_, behind)| behind);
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

fn spans(row: &str, cell: usize) -> impl Iterator<Item = &str> {
    row.split('|')
        .nth(cell)
        .into_iter()
        .flat_map(|cell| cell.split('`').skip(1).step_by(2))
}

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
    let declared: Vec<&(&str, Vec<&str>)> = entries
        .iter()
        .filter(|(name, _)| *name != "default")
        .collect();
    assert!(
        declared.len() >= FEATURES,
        "the manifest declares {} features by this walk",
        declared.len()
    );
    let mut lines = page
        .lines()
        .skip_while(|line| !line.starts_with("| Feature | What it adds | It enables |"));
    let mut faults = Vec::new();
    if !lines.nth(1).is_some_and(|line| line.starts_with("|---")) {
        faults.push("the features' table has no ruled line under its head".to_owned());
    }
    let mut rows: Vec<(&str, Vec<&str>)> = Vec::new();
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
    for (row, _) in &rows {
        if !declared.iter().any(|(name, _)| name == row) {
            faults.push(format!(
                "the table names `{row}`, which the manifest does not declare"
            ));
        }
    }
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

/// A gateway that follows a controller links no listener; `client` is `follower` and `controller`.
#[test]
fn the_follower_feature_turns_on_no_part_of_the_controller() {
    let entries = feature_entries();
    let listed = |name: &str| {
        entries
            .iter()
            .find(|(feature, _)| *feature == name)
            .map_or(&[][..], |(_, words)| words.as_slice())
    };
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
    // Three packages of the server: the admin endpoints' framework, the command line and the
    // gRPC health service. `controller` names each.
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
    // No gate in the crate's files names `client`: neither a gateway nor its test build does, so
    // what stands behind such a gate is not built even where both its parts are on. The gate's
    // text is joined here, so this file holds no such gate.
    let gate = ["feature = \"", "client\""].concat();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for folder in ["src", "tests", "benches"] {
        assert!(
            !held_under(&root.join(folder), &gate),
            "a gate under {folder}/ names `client`, which no build of the gateway names"
        );
    }
}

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

fn stage_table() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stages/registry.rs")
}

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

struct Prose {
    line: usize,
    item: bool,
    text: String,
}

fn item(line: &str) -> Option<&str> {
    let numbered = line.trim_start_matches(|c: char| c.is_ascii_digit());
    if numbered.len() < line.len() {
        return numbered.strip_prefix(". ");
    }
    line.strip_prefix("- ").or_else(|| line.strip_prefix("* "))
}

fn fence(line: &str) -> Option<&str> {
    line.trim().strip_prefix("```").map(str::trim)
}

fn no_prose(line: &str) -> bool {
    line.is_empty() || line.starts_with('#') || line.starts_with('|') || line.starts_with("<!--")
}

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

fn counts(word: &str) -> bool {
    word.contains(|c: char| c.is_ascii_alphanumeric())
}

fn row_cells(row: &str) -> Vec<String> {
    cells_between(row.trim().trim_matches('|'))
}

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

fn sentence(words: usize) -> String {
    let mut sentence = String::from("One");
    for _ in 1..words {
        sentence.push_str(" word");
    }
    sentence.push('.');
    sentence
}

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
fn the_commands_of_three_pages_name_what_the_checkout_holds() {
    for (name, path, shown) in [
        ("README", readme(), README_COMMANDS),
        ("reference", reference(), REFERENCE_COMMANDS),
        ("service's page", service(), SERVICE_COMMANDS),
    ] {
        let page = fs::read_to_string(path).expect("the page is readable");
        let commands = commands(&page);
        assert_eq!(
            commands.len(),
            shown,
            "the {name} shows {shown} commands: a fence was lost, or a new command raises the count"
        );
        let faults: Vec<String> = commands
            .iter()
            .flat_map(|command| command_faults(command))
            .collect();
        assert!(
            faults.is_empty(),
            "the {name} shows commands that name what the checkout does not hold:\n{}",
            faults.join("\n")
        );
    }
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
