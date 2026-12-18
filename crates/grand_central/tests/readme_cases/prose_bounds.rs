//! Cases of the bounds of a short page's prose: the pages held to them,
//! the walk that holds them held to texts of its own, and the one sentence
//! a source row of a page holds.

use super::*;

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
