//! The cases of an audit's document: what is composed, what is refused
//! and by which path, the mark, the kept names, and the text the door
//! writes.

use std::{fs, path::Path};

use super::*;
use crate::document::{
    operator::{test_support::*, Format, MAX_DOCUMENT_BYTES},
    spec::{AppliedSpec, DecodePick, IndexSpec, NamedPlugin, Override, PluginFailure, PRESETS},
};

/// One profile under one written binding, which a sessions rule could
/// stand beside.
const STANDING: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    score: [least-load]\n    pick: best\nbindings:\n  - match: { model: \"*\" }\n    profile: default\n";

/// A pair beside a binding of one profile.
const PAIRED: &str = "apiVersion: smg.policy/v1\nprofiles:\n  \
    pre:\n    filter: [healthy]\n    pick: round-robin\n  \
    dec:\n    filter: [healthy]\n    pick: round-robin\n  \
    one:\n    filter: [healthy]\n    pick: random\nbindings:\n  \
    - match: { model: \"*\" }\n    plan: pd-pair\n    \
    profile: { prefill: pre, decode: dec }\n  \
    - match: { model: \"*\" }\n    profile: one\n";

fn read(document: &str) -> PolicySpec {
    Format::Yaml
        .read(document.as_bytes())
        .expect("a document of the case")
}

/// The audit's refusal of `audited` over `standing`: its path and its
/// words.
fn refusal(standing: &PolicySpec, audited: &PolicySpec) -> (String, String) {
    let refused = composed(standing, audited).expect_err("no audit");
    assert!(matches!(refused, SpecRejected::Audit { .. }), "{refused:?}");
    (refused.field_path(), refused.to_string())
}

/// An audit of a spec that names another profile at the standing
/// binding's place: the standing spec stands as it stood, the audited
/// profile is copied in under the audit's prefix and its own name, and the
/// binding names the copy as its shadow. The composed spec bears the
/// audit's mark, which neither spec bore, and its validator takes it. A
/// spec that writes no binding is read as its validator reads it: one
/// binding of its one profile.
#[test]
fn an_audit_names_the_audited_profile_as_the_standing_bindings_shadow() {
    let (standing, audited) = (read(STANDING), read(RANDOM));
    assert!(!marked(&standing) && !marked(&audited));
    let composed = composed(&standing, &audited).expect("an audit");
    assert!(marked(&composed));

    let profiles: Vec<_> = composed.profiles.keys().map(String::as_str).collect();
    assert_eq!(profiles, ["audit/default", "default"]);
    assert_eq!(composed.profiles["default"], standing.profiles["default"]);
    assert_eq!(
        composed.profiles["audit/default"],
        audited.profiles["default"]
    );
    let [binding] = composed.bindings.as_slice() else {
        panic!("one binding: {:?}", composed.bindings)
    };
    assert_eq!(
        binding.shadow,
        Some(ShadowSpec::Profile("audit/default".to_owned()))
    );
    let mut unshadowed = binding.clone();
    unshadowed.shadow = None;
    assert_eq!([unshadowed], *standing.bindings);
    AppliedSpec::validate(&composed).expect("the composed spec runs");

    // Neither spec writes a binding: the composed one writes the binding
    // the standing spec's validator builds, with its shadow.
    let unbound = super::composed(&read(LEAST_LOAD), &audited).expect("an audit");
    assert_eq!(unbound.bindings, composed.bindings[..]);
    assert_eq!(unbound.profiles, composed.profiles);
    AppliedSpec::validate(&unbound).expect("the composed spec runs");
}

/// A pair names its shadows by side, for the sides whose profile differs,
/// and a binding whose twin names the standing profile again takes none.
/// A profile under another name that states what the standing one states
/// is the standing profile again.
#[test]
fn a_pair_takes_the_audits_profiles_by_side_and_an_unchanged_binding_none() {
    let standing = read(PAIRED);
    let renamed = PAIRED
        .replace(
            "  dec:\n    filter: [healthy]\n    pick: round-robin\n",
            "  later:\n    filter: [healthy]\n    pick: round-robin\n",
        )
        .replace("decode: dec }", "decode: later }");
    let prefill_alone = renamed.replace(
        "  pre:\n    filter: [healthy]\n    pick: round-robin\n",
        "  pre:\n    filter: [healthy]\n    pick: random\n",
    );
    let composed = composed(&standing, &read(&prefill_alone)).expect("an audit");
    let sides = |binding: &BindingSpec| match &binding.shadow {
        Some(ShadowSpec::Sides(sides)) => sides.clone(),
        other => panic!("a pair's shadows by side: {other:?}"),
    };
    assert_eq!(
        sides(&composed.bindings[0]),
        BTreeMap::from([("prefill".to_owned(), "audit/pre".to_owned())])
    );
    assert_eq!(composed.bindings[1].shadow, None);
    assert!(!composed.profiles.contains_key("audit/later"));
    AppliedSpec::validate(&composed).expect("the composed spec runs");

    let both = prefill_alone.replace(
        "  later:\n    filter: [healthy]\n    pick: round-robin\n",
        "  later:\n    filter: [healthy]\n    pick: random\n",
    );
    let composed = super::composed(&standing, &read(&both)).expect("an audit");
    assert_eq!(
        sides(&composed.bindings[0]),
        BTreeMap::from([
            ("decode".to_owned(), "audit/later".to_owned()),
            ("prefill".to_owned(), "audit/pre".to_owned()),
        ])
    );
    AppliedSpec::validate(&composed).expect("the composed spec runs");
}

/// An audit changes nothing a live decision reads: each refusal names the
/// first path that would, in the audit's own words.
#[test]
fn an_audit_that_differs_in_more_than_its_profiles_is_refused_by_the_first_path() {
    let standing = read(PAIRED);
    let audited = |change: fn(&mut PolicySpec)| {
        let mut audited = read(&PAIRED.replace("pick: random", "pick: round-robin"));
        change(&mut audited);
        audited
    };
    let refused = |change: fn(&mut PolicySpec)| refusal(&standing, &audited(change));
    let block = "an audit runs beside the standing spec's own blocks: write this one as the standing spec states it";
    let twin = "an audit's binding differs from the standing spec's binding at its place in its profiles alone";

    let (path, said) = refused(|spec| spec.view.headers.push("x-tier".to_owned()));
    assert_eq!(
        (path.as_str(), said),
        ("view.headers", format!("view.headers: {block}"))
    );
    let (path, _) = refused(|spec| {
        spec.index.insert("m*".to_owned(), IndexSpec::default());
    });
    assert_eq!(path, "index.m*");
    let (path, said) = refused(|spec| {
        let signal = read("apiVersion: smg.policy/v1\nsignals:\n  depth: { unit: requests }\nprofiles:\n  p:\n    pick: random\n");
        spec.signals = signal.signals;
    });
    assert_eq!(
        (path.as_str(), said),
        ("signals.depth", format!("signals.depth: {block}"))
    );
    let (path, _) = refused(|spec| spec.plans.pd_pair.decode = DecodePick::AfterPrefill);
    assert_eq!(path, "plans.pd-pair");
    let (path, _) = refused(|spec| spec.explain.sample = 7);
    assert_eq!(path, "explain.sample");
    // An admission the standing spec does not list, though no binding
    // names it: the block is the standing spec's to state.
    let (path, _) = refused(|spec| {
        let listed = read("apiVersion: smg.policy/v1\nadmissions:\n  held: {}\nprofiles:\n  p:\n    pick: random\n");
        spec.admissions = listed.admissions;
    });
    assert_eq!(path, "admissions.held");

    let (path, said) = refused(|spec| {
        spec.bindings.pop();
    });
    assert_eq!(
        (path.as_str(), said.as_str()),
        (
            "bindings",
            "bindings: an audit writes one binding for each binding of the standing spec, in its order"
        )
    );
    let (path, said) = refused(|spec| spec.bindings[1].matcher.model = "m".to_owned());
    assert_eq!(
        (path.as_str(), said),
        ("bindings[1].match", format!("bindings[1].match: {twin}"))
    );
    let (path, _) = refused(|spec| spec.bindings.swap(0, 1));
    assert_eq!(path, "bindings[0].plan");
    let (path, _) = refused(|spec| spec.bindings[1].profile_override = Override::Allowed);
    assert_eq!(path, "bindings[1].override");
    let (path, _) = refused(|spec| {
        spec.bindings[1].shadow = Some(ShadowSpec::Profile("pre".to_owned()));
    });
    assert_eq!(path, "bindings[1].shadow");

    // A standing binding that names a shadow of its own, where the
    // audit's is due: a binding takes one shadow.
    let mut shadowed = read(PAIRED);
    shadowed.bindings[1].shadow = Some(ShadowSpec::Profile("pre".to_owned()));
    let mut twin = shadowed.clone();
    twin.profiles
        .insert("one".to_owned(), twin.profiles["pre"].clone());
    let (path, said) = refusal(&shadowed, &twin);
    assert_eq!(
        (path.as_str(), said.as_str()),
        (
            "bindings[1].shadow",
            "bindings[1].shadow: the standing binding names a shadow of its own, and a binding takes one: an audit adds none beside it"
        )
    );

    // The standing spec again shadows nothing.
    let (path, said) = refusal(&standing, &standing);
    assert_eq!(
        (path.as_str(), said.as_str()),
        (
            "bindings",
            "bindings: an audit whose profiles are the standing spec's shadows nothing"
        )
    );
}

/// An audit of another encode profile is refused at the binding's `profile.encode` key.
#[test]
fn an_audit_of_another_encode_profile_is_refused_at_the_bindings_profile_key() {
    let epd = "apiVersion: smg.policy/v1\nprofiles:\n  \
        enc:\n    filter: [healthy]\n    pick: round-robin\n  \
        pd:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n  \
        - match: { model: \"*\" }\n    plan: epd\n    \
        profile: { encode: enc, prefill: pd, decode: pd }\n";
    let standing = read(epd);
    let audited = read(&epd.replace(
        "enc:\n    filter: [healthy]\n    pick: round-robin",
        "enc:\n    filter: [healthy]\n    pick: random",
    ));
    let (path, said) = refusal(&standing, &audited);
    assert_eq!(
        (path.as_str(), said.as_str()),
        (
            "bindings[0].profile.encode",
            "bindings[0].profile.encode: the encode side takes no shadow: an audit runs no other encode profile"
        )
    );
}

/// A profile the audited spec states for itself runs as the shadow of a
/// binding that names it for its live decisions, and nowhere else. One
/// that a canary or a binding's own shadow names, one no binding names and
/// one the audit adds refuse the audit by their names: an audit leaves no
/// change out in silence.
#[test]
fn a_profile_an_audit_cannot_run_as_a_shadow_refuses_it_by_its_name() {
    let beside = "a canary or a shadow of the standing spec names this profile, and an audit runs no other in their place: write it as the standing spec states it";
    let unrun = "no binding names this profile for its live decisions, so an audit runs it nowhere: write it as the standing spec states it, or leave it out";
    // `PAIRED` with one profile more, and `binding` behind its last binding.
    let with = |profile: &str, binding: &str| {
        let stated =
            format!("  {profile}:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n");
        format!("{}{binding}", PAIRED.replace("bindings:\n", &stated))
    };
    let changed = |document: &str, profile: &str| {
        let mut audited = read(document);
        let stated = audited.profiles.get_mut(profile).expect("a profile");
        stated.filter.clear();
        audited
    };

    // A canary's profile, the one difference: no binding's shadow runs it.
    let canaried = with("try", "    canary: { profile: try, percent: 10 }\n");
    let (path, said) = refusal(&read(&canaried), &changed(&canaried, "try"));
    assert_eq!(
        (path.as_str(), said),
        ("profiles.try", format!("profiles.try: {beside}"))
    );
    // A standing binding's own shadow, where no side is due.
    let shadowed = with("try", "    shadow: try\n");
    let (path, _) = refusal(&read(&shadowed), &changed(&shadowed, "try"));
    assert_eq!(path, "profiles.try");
    // A profile a binding takes as its shadow, which a canary names too.
    let both = format!("{PAIRED}    canary: {{ profile: pre, percent: 10 }}\n");
    let (path, _) = refusal(&read(&both), &changed(&both, "pre"));
    assert_eq!(path, "profiles.pre");

    // A profile no binding names, stated unlike beside a shadow that is
    // due, and one the audit adds.
    let spare = with("spare", "");
    let mut audited = changed(&spare, "one");
    let stated = audited.profiles.get_mut("spare").expect("a profile");
    stated.filter.clear();
    let (path, said) = refusal(&read(&spare), &audited);
    assert_eq!(
        (path.as_str(), said),
        ("profiles.spare", format!("profiles.spare: {unrun}"))
    );
    let (path, _) = refusal(&read(PAIRED), &changed(&spare, "one"));
    assert_eq!(path, "profiles.spare");
}

/// The one thing an audit adds beside its profiles is the `plugins` entry
/// a copied profile names. An entry the standing spec states is stated
/// alike, whichever profile names it, and one only an unchanged profile
/// names is not added.
#[test]
fn an_audit_adds_the_plugins_its_copied_profiles_name() {
    let standing = read(STANDING);
    let mut audited = read(RANDOM);
    let named = |failure| NamedPlugin {
        failure,
        ..NamedPlugin::default()
    };
    audited
        .profiles
        .get_mut("default")
        .expect("the one profile")
        .filter
        .push("tiers".into());
    let entries = [
        ("tiers", PluginFailure::Closed),
        ("unnamed", PluginFailure::Open),
    ];
    for (name, failure) in entries {
        audited.plugins.insert(name.to_owned(), named(failure));
    }
    let composed = composed(&standing, &audited).expect("an audit");
    assert_eq!(
        composed.plugins,
        BTreeMap::from([("tiers".to_owned(), named(PluginFailure::Closed))])
    );

    // The standing spec names the plugin itself, under another word.
    let mut stated = standing.clone();
    let profile = stated.profiles.get_mut("default").expect("the one profile");
    profile.filter.push("tiers".into());
    stated
        .plugins
        .insert("tiers".to_owned(), named(PluginFailure::Open));
    let (path, said) = refusal(&stated, &audited);
    assert_eq!(
        (path.as_str(), said.as_str()),
        (
            "plugins.tiers",
            "plugins.tiers: an audit names a plugin of the standing spec as the standing spec states it"
        )
    );

    // An unchanged profile alone names it: the entry is the standing
    // spec's to state all the same.
    let mut unchanged = stated.clone();
    unchanged
        .plugins
        .insert("tiers".to_owned(), named(PluginFailure::Closed));
    let (path, _) = refusal(&stated, &unchanged);
    assert_eq!(path, "plugins.tiers");
}

/// An audit over a standing audit starts from the standing spec less the
/// first audit: the second composed spec holds no profile, no shadow and
/// no plugin of the first, and is the one the second audit composes over
/// the spec the first was composed over.
#[test]
fn a_second_audit_holds_no_key_of_the_first() {
    let standing = read(PAIRED);
    let mut first = read(&PAIRED.replace("pick: random", "pick: round-robin"));
    let profile = first.profiles.get_mut("one").expect("a profile");
    profile.filter.push("tiers".into());
    first
        .plugins
        .insert("tiers".to_owned(), NamedPlugin::default());
    let second = read(
        &PAIRED
            .replace(
                "  pre:\n    filter: [healthy]\n    pick: round-robin\n",
                "  ahead:\n    pick: random\n",
            )
            .replace("prefill: pre,", "prefill: ahead,"),
    );

    let audited = composed(&standing, &first).expect("the first audit");
    assert!(audited.profiles.contains_key("audit/one"));
    assert!(audited.plugins.contains_key("tiers"));
    assert_eq!(base(&audited), standing);

    let again = composed(&audited, &second).expect("the second audit");
    assert_eq!(again, composed(&standing, &second).expect("the same audit"));
    let profiles: Vec<_> = again.profiles.keys().map(String::as_str).collect();
    assert_eq!(profiles, ["audit/ahead", "dec", "one", "pre"]);
    assert!(again.plugins.is_empty(), "{:?}", again.plugins);
    assert_eq!(again.bindings[1].shadow, None);
}

/// An audit's base digests as the file the audit was composed over,
/// whatever the composition wrote beside it: the binding of a spec that
/// writes none, a plugin the audit alone names, a pair's shadows by side,
/// and a second audit over the first. A spec of one profile that writes
/// its one binding out composes into the same spec as one that writes
/// none, so the base is either file. No other spec is the base: not the
/// composed spec and not the audited one. A spec that bears no mark has
/// no base.
#[test]
fn an_audits_base_digests_as_the_file_it_was_composed_over() {
    let digest = |spec: &PolicySpec| spec.digest().expect("a digest");
    let base_of = |audit: &PolicySpec| {
        let base = based(audit).expect("its digests");
        base.expect("an audit's spec")
    };
    let audited = read(RANDOM);

    // No binding written, and the same spec with its one binding written.
    let (bare, written) = (read(LEAST_LOAD), read(STANDING));
    assert_ne!(digest(&bare), digest(&written), "bindings as written");
    for file in [&bare, &written] {
        assert!(based(file).expect("its digests").is_none(), "no mark");
        let audit = composed(file, &audited).expect("an audit");
        let base = base_of(&audit);
        assert!(base.is(digest(&bare)) && base.is(digest(&written)));
        assert!(!base.is(digest(&audit)) && !base.is(digest(&audited)));
    }

    // A plugin the audit alone names.
    let mut plugged = read(RANDOM);
    let profile = plugged.profiles.get_mut("default").expect("a profile");
    profile.filter.push("tiers".into());
    plugged
        .plugins
        .insert("tiers".to_owned(), NamedPlugin::default());
    let audit = composed(&bare, &plugged).expect("an audit");
    assert!(audit.plugins.contains_key("tiers"));
    assert!(base_of(&audit).is(digest(&bare)));

    // A pair's shadows by side: its bindings are written, and are the
    // base's one form.
    let paired = read(PAIRED);
    let ahead = PAIRED.replace(
        "  pre:\n    filter: [healthy]\n    pick: round-robin\n",
        "  pre:\n    filter: [healthy]\n    pick: random\n",
    );
    let first = composed(&paired, &read(&ahead)).expect("an audit");
    assert!(matches!(
        first.bindings[0].shadow,
        Some(ShadowSpec::Sides(_))
    ));
    let base = base_of(&first);
    assert!(base.is(digest(&paired)) && !base.is(digest(&bare)));

    // A second audit over the first, over a pair and over no binding.
    let other = read(&PAIRED.replace("pick: random", "pick: round-robin"));
    let second = composed(&first, &other).expect("the second audit");
    assert!(base_of(&second).is(digest(&paired)));
    let unbound = composed(&bare, &audited).expect("an audit");
    let other = read(&RANDOM.replace("pick: random", "pick: round-robin"));
    let second = composed(&unbound, &other).expect("the second audit");
    assert!(base_of(&second).is(digest(&bare)));
}

/// No document an operator hands over writes a profile under the audit's
/// prefix: the first such profile is refused by its path. A name that
/// only begins like the prefix is a name like any other.
#[test]
fn a_profile_under_the_audits_prefix_is_refused_by_its_name() {
    let checked = |document: &str| read(document).writes_no_audit_profile();
    checked(STANDING).expect("no kept name");
    let near = STANDING
        .replace("  default:\n", "  audit:\n")
        .replace("profile: default", "profile: audit");
    checked(&near).expect("no kept name");

    let kept = STANDING
        .replace("  default:\n", "  audit/default:\n")
        .replace("profile: default", "profile: audit/default");
    let refused = checked(&kept).expect_err("a kept name");
    assert_eq!(refused.field_path(), "profiles.audit/default");
    assert_eq!(
        refused.to_string(),
        "profiles.audit/default: a profile name under `audit/` is kept for the profiles an audit adds: write another name"
    );
}

/// The fenced YAML document under a corpus item's `## Expected spec`
/// heading.
fn expected_document(item: &str) -> &str {
    let section = &item[item.find("## Expected spec").expect("the heading")..];
    let body = &section[section.find("```yaml").expect("a fence") + "```yaml".len()..];
    body[..body.find("```").expect("the fence's end")].trim_start_matches('\n')
}

/// The door's writer of a spec as text, over every document of the
/// crate's corpus and every preset: what it writes reads back, by the
/// read every source's document passes, to the digest of what was
/// written and to the spec itself, under the line the writer was handed.
#[test]
fn every_corpus_document_reads_back_to_one_digest_as_the_door_writes_it() {
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus");
    let items = fs::read_dir(&corpus).expect("the corpus");
    let mut specs: Vec<(String, PolicySpec)> = items
        .map(|item| {
            let path = item.expect("an entry").path();
            let text = fs::read_to_string(&path).expect("an item");
            (path.display().to_string(), read(expected_document(&text)))
        })
        .collect();
    assert!(specs.len() >= 28, "{} items", specs.len());
    for preset in PRESETS {
        let spec = PolicySpec::preset(preset).expect("a preset of this build");
        specs.push((preset.to_owned(), spec));
    }
    for (name, spec) in specs {
        let (text, digest) = written(spec.clone(), 7).unwrap_or_else(|e| panic!("{name}: {e}"));
        let back = Format::Yaml
            .read(&text)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(back.generation, 7, "{name}");
        assert_eq!(back.digest(), Ok(digest), "{name}");
        assert_eq!(spec.digest(), Ok(digest), "{name}");
        let mut lined = spec;
        lined.generation = 7;
        assert_eq!(back, lined, "{name}");
    }
}

/// The composed document is held to the bound a source hands over, by a
/// refusal of its own that states its size.
#[test]
fn a_composed_document_over_the_bound_is_refused_by_its_own_size() {
    let (document, _) = document_of(usize::try_from(MAX_DOCUMENT_BYTES).expect("it fits") - 64);
    let large = Format::Yaml
        .read(&document)
        .expect("a document at the bound");
    let mut audited = large.clone();
    audited.profiles.insert(
        "default".to_owned(),
        read(RANDOM).profiles["default"].clone(),
    );
    let composed = composed(&large, &audited).expect("an audit");
    let refused = written(composed, 2).expect_err("over the bound");
    let SpecRejected::AuditTooLarge(len) = refused else {
        panic!("{refused:?}")
    };
    assert!(len > MAX_DOCUMENT_BYTES, "{len}");
    assert_eq!(refused.field_path(), "");
    assert_eq!(
        refused.to_string(),
        format!("the audit's composed document is {len} bytes; at most 131072")
    );
}
