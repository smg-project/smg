//! The case of the pages' links: the paths and the headings they name, and
//! the reading of a heading's anchor and of a link's target on short texts.

use super::*;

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
    // No other walk reads the design's pages, so their links are held here
    // too. A name of the list that `docs/` does not hold is refused first.
    for (name, path) in design() {
        assert!(
            path.is_file(),
            "the list of the design's pages names {name}, and `docs/` holds no such page"
        );
        let dead = dead_links(&path);
        assert!(
            dead.is_empty(),
            "the design's page {name} holds links that lead nowhere:\n{}",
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

#[test]
fn each_dry_run_links_to_how_its_host_applies_a_change() {
    let page = include_str!("../../docs/try-a-change-safely.md");
    let location = page
        .lines()
        .find(|line| line.starts_with("| A dry run |"))
        .and_then(|row| row.split('|').nth(4))
        .expect("the dry run has a 'Where it runs' cell");
    let cases = [
        (
            "--check-policy-spec",
            "## In the gateway alone",
            "exits without starting the gateway",
            [
                "watches its `--policy-spec` file",
                "and applies accepted edits without a restart",
                "about a second",
                "30 seconds",
                "keeps the running spec",
                "run-in-the-gateway.md#edit-the-file-while-the-gateway-runs",
            ],
        ),
        (
            "DRY_RUN",
            "## Check and apply a spec at the controller",
            "changes nothing",
            [
                "`--lease-file`",
                "`--lease-name`",
                "requires `--spec-file`",
                "refuses `--spec-store`",
                "leader returns `read_only`",
                "`ENFORCE` and `RollbackPolicySpec`",
            ],
        ),
    ];
    let mut missing = Vec::new();
    for (check, heading, effect, live) in cases {
        let anchor = anchors(heading).pop().expect("one heading");
        let link = format!("[`{check}`](#{anchor})");
        if !location.contains(&link) {
            missing.push(link);
        }
        let (_, rest) = page.split_once(heading).expect("the linked heading");
        let section = rest.split("\n## ").next().expect("the linked section");
        let blocks = prose(section);
        let dry_run = [check, effect];
        for rule in [dry_run.as_slice(), live.as_slice()] {
            if !blocks
                .iter()
                .any(|block| rule.iter().all(|part| block.text.contains(*part)))
            {
                missing.push(format!("{rule:?} together under {heading}"));
            }
        }
    }
    assert!(missing.is_empty(), "missing from the page: {missing:?}");
}

#[test]
fn the_controller_section_shows_how_to_send_and_number_spec_changes() {
    let page = include_str!("../../docs/try-a-change-safely.md");
    let (_, rest) = page
        .split_once("\n## Check and apply a spec at the controller\n")
        .expect("the controller section");
    let section = rest.split("\n## ").next().expect("the controller section");
    let blocks = prose(section);
    let cases: &[(&str, &[&str])] = &[
        (
            "CLI commands and instructions",
            &[
                "`smg spec`",
                "`get`",
                "`apply --dry-run`",
                "`apply`",
                "`rollback`",
                "run-as-a-service.md#5-change-the-spec",
            ],
        ),
        (
            "calls that need a gRPC client",
            &[
                "gRPC client",
                "`AUDIT`",
                "historical generation",
                "`GetPolicySpec`",
            ],
        ),
        (
            "generation numbering in a spec store",
            &[
                "Omit `generation`",
                "`--spec-store`",
                "one above the greater of the running generation and the highest stored generation",
                "rejected files",
            ],
        ),
    ];
    let mut missing = Vec::new();
    for (name, required) in cases {
        if !blocks
            .iter()
            .any(|block| required.iter().all(|part| block.text.contains(*part)))
        {
            missing.push(*name);
        }
    }
    assert!(
        missing.is_empty(),
        "missing from the controller section: {missing:?}"
    );
}
