use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    process::Command,
};

use serde_json::{json, Value};

const THIS_CRATE: &str = "smg-worker-types";
const PROTOCOL_CRATE: &str = "openai-protocol";

type Outcome<T> = Result<T, Box<dyn Error>>;

struct Member {
    linked: Vec<String>,
    default_layer: Vec<String>,
}

fn cargo_metadata() -> Outcome<Value> {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--no-deps", "--format-version", "1"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()?;
    assert!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn this_package(metadata: &Value) -> Outcome<&Value> {
    const NAME: &str = env!("CARGO_PKG_NAME");
    metadata["packages"]
        .as_array()
        .and_then(|packages| packages.iter().find(|package| package["name"] == NAME))
        .ok_or_else(|| format!("cargo metadata lists no {NAME}").into())
}

fn default_optionals(features: &Value) -> BTreeSet<String> {
    let mut optionals = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut queue = vec!["default".to_owned()];
    while let Some(feature) = queue.pop() {
        if !seen.insert(feature.clone()) {
            continue;
        }
        let Some(entries) = features[feature.as_str()].as_array() else {
            continue;
        };
        for entry in entries.iter().filter_map(Value::as_str) {
            if let Some(dependency) = entry.strip_prefix("dep:") {
                optionals.insert(dependency.to_owned());
            } else if let Some((dependency, _)) = entry.split_once('/') {
                if !dependency.ends_with('?') {
                    optionals.insert(dependency.to_owned());
                }
            } else {
                optionals.insert(entry.to_owned());
                queue.push(entry.to_owned());
            }
        }
    }
    optionals
}

fn members(metadata: &Value) -> Outcome<BTreeMap<String, Member>> {
    let packages = metadata["packages"]
        .as_array()
        .ok_or("the metadata lists no packages")?;
    let mut out = BTreeMap::new();
    for package in packages {
        let name = package["name"].as_str().ok_or("a package has no name")?;
        let dependencies = package["dependencies"]
            .as_array()
            .ok_or("a package lists no dependencies")?;
        let switched_on = default_optionals(&package["features"]);
        let mut member = Member {
            linked: Vec::new(),
            default_layer: Vec::new(),
        };
        for dependency in dependencies {
            if dependency["kind"].as_str() == Some("dev") {
                continue;
            }
            let dependency_name = dependency["name"]
                .as_str()
                .ok_or("a dependency has no name")?;
            let key = dependency["rename"].as_str().unwrap_or(dependency_name);
            member.linked.push(dependency_name.to_owned());
            if dependency["optional"].as_bool() != Some(true) || switched_on.contains(key) {
                member.default_layer.push(dependency_name.to_owned());
            }
        }
        out.insert(name.to_owned(), member);
    }
    Ok(out)
}

fn chain_from(
    members: &BTreeMap<String, Member>,
    first_hops: fn(&Member) -> &Vec<String>,
) -> Outcome<Option<Vec<String>>> {
    let this = members
        .get(THIS_CRATE)
        .ok_or("the workspace has no smg-worker-types")?;
    if !members.contains_key(PROTOCOL_CRATE) {
        return Err("the workspace has no openai-protocol".into());
    }
    let mut seen = BTreeSet::new();
    let mut stack: Vec<Vec<String>> = first_hops(this)
        .iter()
        .map(|first| vec![THIS_CRATE.to_owned(), first.clone()])
        .collect();
    while let Some(chain) = stack.pop() {
        let Some(last) = chain.last() else {
            continue;
        };
        if last == PROTOCOL_CRATE {
            return Ok(Some(chain));
        }
        if !seen.insert(last.clone()) {
            continue;
        }
        let Some(member) = members.get(last) else {
            continue;
        };
        for next in &member.linked {
            let mut longer = chain.clone();
            longer.push(next.clone());
            stack.push(longer);
        }
    }
    Ok(None)
}

#[test]
fn no_feature_links_anything_that_links_the_protocol_crate() -> Outcome<()> {
    let members = members(&cargo_metadata()?)?;
    assert_eq!(chain_from(&members, |this| &this.default_layer)?, None);
    assert_eq!(chain_from(&members, |this| &this.linked)?, None);
    Ok(())
}

#[test]
fn the_default_feature_set_is_empty_and_its_layer_is_six_crates() -> Outcome<()> {
    let metadata = cargo_metadata()?;
    assert_eq!(this_package(&metadata)?["features"]["default"], json!([]));
    let mut layer = members(&metadata)?
        .remove(THIS_CRATE)
        .ok_or("the workspace has no smg-worker-types")?
        .default_layer;
    layer.sort();
    assert_eq!(
        layer,
        [
            "bitflags",
            "schemars",
            "serde",
            "serde_json",
            "serde_with",
            "url"
        ]
    );
    Ok(())
}
