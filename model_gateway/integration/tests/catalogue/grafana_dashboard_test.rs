#![expect(clippy::expect_used, reason = "test failures should panic")]

use std::{
    collections::{BTreeSet, HashMap},
    fs,
};

use regex::Regex;
use serde_json::Value;

use super::{repo_root, rust_files};

const DASHBOARD: &str = "deploy/helm/smg/templates/grafana-dashboard.yaml";
const SOURCE_ROOTS: &[&str] = &["model_gateway/src", "crates"];

fn rendered_dashboard() -> String {
    let template =
        fs::read_to_string(repo_root().join(DASHBOARD)).expect("the chart ships the dashboard");
    let (_, block) = template
        .split_once("smg-dashboard.json: |\n")
        .expect("the ConfigMap carries smg-dashboard.json");
    let (block, _) = block
        .split_once("{{- end }}")
        .expect("the template closes its `if`");
    let json = block
        .lines()
        .map(|line| line.strip_prefix("    ").unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n")
        .replace(r#"{{ "{{" }}"#, "{{")
        .replace(r#"{{ "}}" }}"#, "}}");
    Regex::new(r"\{\{\s*include\b[^}]*\}\}")
        .expect("valid regex")
        .replace_all(&json, "smg")
        .into_owned()
}

fn panels(container: &Value) -> Vec<&Value> {
    container["panels"]
        .as_array()
        .map(|list| {
            list.iter()
                .flat_map(|panel| std::iter::once(panel).chain(panels(panel)))
                .collect()
        })
        .unwrap_or_default()
}

fn title(panel: &Value) -> &str {
    panel["title"].as_str().unwrap_or_default()
}

fn queries(panel: &Value) -> Vec<&str> {
    panel["targets"]
        .as_array()
        .map(|targets| {
            targets
                .iter()
                .map(|target| target["expr"].as_str().unwrap_or_default())
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Default)]
struct Catalogue {
    families: BTreeSet<String>,
    histograms: BTreeSet<String>,
}

impl Catalogue {
    fn from_sources() -> Self {
        let describe = Regex::new(
            r#"describe_(counter|gauge|histogram)!\(\s*(?:"(smg_[a-z0-9_]+)"|(?:[a-z_][a-z0-9_]*::)*([A-Z][A-Z0-9_]*))"#,
        )
        .expect("valid regex");
        let constant = Regex::new(r#"const ([A-Z][A-Z0-9_]*): &str = "(smg_[a-z0-9_]+)""#)
            .expect("valid regex");
        let mut files = Vec::new();
        for root in SOURCE_ROOTS {
            rust_files(&repo_root().join(root), &mut files);
        }
        let texts: Vec<String> = files
            .iter()
            .map(|path| fs::read_to_string(path).expect("a source file reads"))
            .collect();
        // A constant named by path (`telemetry::OUTPUTS`) lives in another file, so it is usable
        // only while its name has one value across the sources.
        let mut everywhere: HashMap<&str, BTreeSet<&str>> = HashMap::new();
        for text in &texts {
            for cap in constant.captures_iter(text) {
                if let (Some(name), Some(value)) = (cap.get(1), cap.get(2)) {
                    everywhere
                        .entry(name.as_str())
                        .or_default()
                        .insert(value.as_str());
                }
            }
        }
        let mut catalogue = Self::default();
        for text in &texts {
            let constants: HashMap<&str, &str> = constant
                .captures_iter(text)
                .filter_map(|cap| Some((cap.get(1)?.as_str(), cap.get(2)?.as_str())))
                .collect();
            for cap in describe.captures_iter(text) {
                let family = cap.get(2).map(|m| m.as_str()).or_else(|| {
                    let name = cap.get(3)?.as_str();
                    constants.get(name).copied().or_else(|| {
                        let values = everywhere.get(name)?;
                        (values.len() == 1).then(|| *values.iter().next().expect("one value"))
                    })
                });
                let Some(family) = family else {
                    continue;
                };
                if cap.get(1).is_some_and(|kind| kind.as_str() == "histogram") {
                    catalogue.histograms.insert(family.to_owned());
                }
                catalogue.families.insert(family.to_owned());
            }
        }
        assert!(
            !catalogue.families.is_empty(),
            "no described family under {SOURCE_ROOTS:?}; the registry moved?"
        );
        catalogue
    }

    fn family_of<'a>(&self, series: &'a str) -> Option<&'a str> {
        if self.families.contains(series) {
            return Some(series);
        }
        ["_bucket", "_sum", "_count"]
            .iter()
            .find_map(|suffix| series.strip_suffix(suffix))
            .filter(|family| self.histograms.contains(*family))
    }
}

#[test]
fn the_dashboard_is_json_and_every_panel_has_a_query() {
    let dashboard: Value =
        serde_json::from_str(&rendered_dashboard()).expect("the rendered dashboard is JSON");
    let all = panels(&dashboard);
    assert!(!all.is_empty(), "the dashboard has no panel");
    for panel in all {
        if panel["type"] == "row" {
            continue;
        }
        let title = title(panel);
        assert!(!title.is_empty(), "a panel has no title: {panel}");
        let queries = queries(panel);
        assert!(!queries.is_empty(), "panel `{title}` has no target");
        assert!(
            queries.iter().all(|expr| !expr.is_empty()),
            "panel `{title}` has a target without an expr"
        );
    }
}

#[test]
fn every_family_a_panel_queries_is_described() {
    let dashboard: Value =
        serde_json::from_str(&rendered_dashboard()).expect("the rendered dashboard is JSON");
    let catalogue = Catalogue::from_sources();
    let series = Regex::new(r"smg_[a-z0-9_]+").expect("valid regex");
    let mut unknown = Vec::new();
    for panel in panels(&dashboard) {
        for expr in queries(panel) {
            for name in series.find_iter(expr) {
                if catalogue.family_of(name.as_str()).is_none() {
                    unknown.push(format!(
                        "panel `{}` queries {}",
                        title(panel),
                        name.as_str()
                    ));
                }
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "{} dashboard series belong to no described family:\n{}",
        unknown.len(),
        unknown.join("\n")
    );
}
