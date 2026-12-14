//! The cases of the applied generation: what a generation answers (how
//! deep its stages read the block hashes, its engine's needs, its view's
//! lists, a binding's key sources and whether the view names a target, the
//! bindings' overload switch, its pairing mode, and its digest, computed
//! or handed on), what a host's build refuses or builds at a validation,
//! and what a later generation keeps of the standing one: a profile's
//! stages and a count of sends. A case's document starts as a preset of
//! the build or as text that a maker of the spec's own cases reads.

use std::collections::BTreeMap;

use super::*;
#[cfg(feature = "in-process")]
use crate::tracking::dispatch_credit::DispatchCredit;
use crate::{
    document::spec::{
        tests::{doc, spec_with_score, spec_with_view},
        AffinitySource, OverloadSpec, OverloadWord, ScoreSpec, ScoreStage, ViewListPositions,
        PRESETS,
    },
    engine::{Candidate, Constraints, Filter, Picker, RequestFacts, Scorer, Targets, TieBand},
    stages::Lifecycle,
};

#[test]
fn an_applied_generation_reads_block_hashes_as_deep_as_its_stages_do() {
    use HashKind::{Text, Token};

    let preset = |name: &str| {
        let mut document = PolicySpec::preset(name).expect("a preset of this build");
        document.generation = 1;
        document
    };
    let applied =
        |document: &PolicySpec| AppliedSpec::validate(document).expect("the document validates");
    // The source each prefix stage a document states with parameters
    // reads, as the presets state theirs.
    let read_from = |document: &mut PolicySpec, source: AffinitySource| {
        let stages = document.profiles.values_mut();
        for stage in stages.flat_map(|profile| &mut profile.score) {
            if let ScoreSpec::Params(ScoreStage::PrefixAffinity(params)) = stage {
                params.source = Some(source);
            }
        }
    };
    // No stage of the random preset reads the hashes, and the unbound
    // start has no stage.
    let random = applied(&preset("random"));
    assert_eq!(random.block_hashes_read(Token, 0), 0);
    assert_eq!(random.block_hashes_read(Text, 0), 0);
    assert_eq!(AppliedSpec::unbound().block_hashes_read(Token, 0), 0);
    assert_eq!(AppliedSpec::unbound().max_block_hashes(), 256);
    // A prefix key 256 tokens deep, in the request's own blocks: 16 of
    // the view's 16 tokens, 32 of a request counted by 8 and 8 of one
    // counted by 32, and of a text its 1,024 characters in blocks of
    // the size it was counted by. The cap stays the document's.
    let mut keyed = preset("prefix_hash");
    let ring = applied(&keyed);
    assert_eq!(ring.block_hashes_read(Token, 0), 16);
    assert_eq!(ring.block_hashes_read(Token, 8), 32);
    assert_eq!(ring.block_hashes_read(Token, 32), 8);
    assert_eq!(ring.block_hashes_read(Text, 0), 64);
    assert_eq!(ring.block_hashes_read(Text, 64), 16);
    assert_eq!(ring.max_block_hashes(), 256);
    // A request that names no block size is counted by the view's, and
    // no depth is past the view's cap.
    keyed.view.block_size = Some(32);
    keyed.view.max_block_hashes = 24;
    let ring = applied(&keyed);
    assert_eq!(ring.max_block_hashes(), 24);
    assert_eq!(ring.block_hashes_read(Token, 0), 8);
    assert_eq!(ring.block_hashes_read(Text, 0), 24);
    // The controller's door builds a generation under a digest it took
    // already: that builder keeps the depth too.
    #[cfg(feature = "controller")]
    {
        let digest = keyed.digest().expect("the document digests");
        let applied =
            AppliedSpec::validate_digested(&keyed, digest, &StageRegistry::builtin(), &[])
                .expect("the preset validates");
        assert_eq!(applied.block_hashes_read(Token, 0), 8);
    }
    // A stage with no depth of its own reads to the view's cap.
    let mut held = preset("cache_aware");
    assert_eq!(applied(&held).block_hashes_read(Token, 0), 256);
    held.view.max_block_hashes = 128;
    // A kind no stage declares is read by none. The prefix stage
    // declares text hashes where its source reads the record of sent
    // prefixes, and none where it reads cache events alone.
    read_from(&mut held, AffinitySource::Index);
    assert_eq!(applied(&held).block_hashes_read(Token, 0), 128);
    assert_eq!(applied(&held).block_hashes_read(Text, 4), 0);
    read_from(&mut held, AffinitySource::Merged);
    assert_eq!(applied(&held).block_hashes_read(Text, 4), 128);
    // A generation reads as deep as the deepest of its profiles.
    let two = doc(r#"{"apiVersion":"smg.policy/v1",
            "profiles":{
              "p":{"score":[{"consistent-hash":{"prefix_tokens":256}}],"pick":"best"},
              "q":{"score":[{"consistent-hash":{"prefix_tokens":512}}],"pick":"best"}},
            "bindings":[{"match":{"model":"a*"},"profile":"p"},
                {"match":{"model":"*"},"profile":"q"}]}"#);
    assert_eq!(applied(&two).block_hashes_read(Token, 0), 32);
    // Under a view's boundaries a prefix key is read at the deepest one
    // a request reaches, so the generation reads as deep as that one,
    // and no shallower than the key's own depth.
    let mut levelled = preset("prefix_hash");
    levelled.view.boundaries = vec![64, 1024];
    assert_eq!(applied(&levelled).block_hashes_read(Token, 0), 64);
    levelled.view.boundaries = vec![64];
    assert_eq!(applied(&levelled).block_hashes_read(Token, 0), 16);
}

/// A guest stage of each kind, under the name it is registered by, that
/// declares the request's token hashes and names no depth.
#[derive(Debug)]
struct ReadsHashes(&'static str);

impl ReadsHashes {
    fn declared() -> Needs {
        Needs {
            token_hashes: true,
            ..Needs::default()
        }
    }
}

impl Lifecycle for ReadsHashes {}

impl Filter for ReadsHashes {
    fn name(&self) -> &'static str {
        self.0
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn needs(&self) -> Needs {
        Self::declared()
    }
}

impl Scorer for ReadsHashes {
    fn name(&self) -> &'static str {
        self.0
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(0.0);
        TieBand::NORMALIZED
    }

    fn needs(&self) -> Needs {
        Self::declared()
    }
}

impl Picker for ReadsHashes {
    fn name(&self) -> &'static str {
        self.0
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
    }

    fn needs(&self) -> Needs {
        Self::declared()
    }
}

#[test]
fn a_stage_that_names_no_depth_reads_the_block_hashes_to_the_cap() {
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("hashing-filter", || Box::new(ReadsHashes("hashing-filter")))
        .and_then(|catalog| {
            catalog.scorer("hashing-scorer", || Box::new(ReadsHashes("hashing-scorer")))
        })
        .and_then(|catalog| {
            catalog.picker("hashing-picker", || Box::new(ReadsHashes("hashing-picker")))
        })
        .expect("three free names");
    let depth = |profile: &str| {
        let document = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{profile}}}}}"#
        ));
        let (_, depth, _) = document
            .built(&catalog, &[])
            .expect("the document validates");
        depth.read
    };
    assert_eq!(depth(r#"{"pick":"random"}"#), HashDepth::Unread);
    // A guest of each kind declares the hashes and names no depth.
    for profile in [
        r#"{"filter":["hashing-filter"],"pick":"random"}"#,
        r#"{"score":["hashing-scorer"],"pick":"best"}"#,
        r#"{"pick":"hashing-picker"}"#,
    ] {
        assert_eq!(depth(profile), HashDepth::Whole, "{profile}");
    }
    // A prefix key reads to its own depth, and beside a stage that
    // reads the list whole the generation reads it whole.
    let key = r#"{"consistent-hash":{"prefix_tokens":256}}"#;
    assert_eq!(
        depth(&format!(r#"{{"score":[{key}],"pick":"best"}}"#)),
        HashDepth::Tokens(256)
    );
    assert_eq!(
        depth(&format!(
            r#"{{"score":[{key},"hashing-scorer"],"pick":"best"}}"#
        )),
        HashDepth::Whole
    );
}

#[test]
fn a_generation_is_refused_for_a_header_the_host_denies() {
    let tenant = spec_with_view(r#"{"headers":["x-smg-tenant-id"]}"#);
    assert!(AppliedSpec::validate(&tenant).is_ok());
    assert_eq!(
        AppliedSpec::validate_with(&tenant, &["X-SMG-Tenant-Id"]).err(),
        Some(SpecError::DeniedHeader {
            path: "view.headers[0]".into(),
            name: "x-smg-tenant-id".into()
        })
    );
}

#[test]
fn a_generation_declares_the_needs_of_its_engine() {
    for name in PRESETS {
        let document = PolicySpec::preset(name).expect(name);
        let applied = AppliedSpec::validate(&document).expect(name);
        assert_eq!(applied.needs(), applied.engine().needs(), "{name}");
    }
    let cache_aware = PolicySpec::preset("cache_aware").expect("a preset of this build");
    let needs = AppliedSpec::validate(&cache_aware)
        .expect("a preset validates")
        .needs();
    assert!(needs.loads && needs.events && needs.affinity);
}

#[test]
fn the_lists_read_a_worker_by_position_and_by_bit() {
    let labels = |pairs: &[(&str, &str)]| -> BTreeMap<String, String> {
        let owned = |(key, value): &(&str, &str)| ((*key).to_string(), (*value).to_string());
        pairs.iter().map(owned).collect()
    };
    let spec = spec_with_view(
        r#"{"labels":["tier","tier=gold","note=a=b"],"zones":["east","west"],"runtimes":["alpha","beta"]}"#,
    );
    let applied = AppliedSpec::validate(&spec).expect("the document validates");
    let lists = applied.lists();
    assert!(!lists.is_empty());
    let held = labels(&[("tier", "gold"), ("note", "a=b")]);
    let gold = lists.positions("beta", Some("west"), &held);
    assert_eq!((gold.engine_kind, gold.zone, gold.labels), (2, 2, 0b111));
    assert_eq!(lists.outside("beta", Some("west")), (false, false));
    let held = labels(&[("tier", "silver"), ("note", "a")]);
    let silver = lists.positions("alpha", Some("east"), &held);
    assert_eq!(
        (silver.engine_kind, silver.zone, silver.labels),
        (1, 1, 0b001)
    );
    // Each position is read from its own list: this worker's family
    // stands second among the families, and its zone first among the
    // zones.
    let apart = lists.positions("beta", Some("east"), &labels(&[]));
    assert_eq!((apart.engine_kind, apart.zone), (2, 1));
    // A bit is the selector's place in the list, whatever the keys'
    // order: two selectors of one key stand apart here.
    let mixed = spec_with_view(r#"{"labels":["z","b=1","m","b","a=2","q=x"]}"#);
    let mixed = AppliedSpec::validate(&mixed).expect("the document validates");
    let held = labels(&[("a", "2"), ("b", "1"), ("c", "9"), ("m", ""), ("q", "y")]);
    assert_eq!(mixed.lists().positions("", None, &held).labels, 0b01_1110);
    // A name the list does not hold reads 0, and the narrow reader says
    // it stands outside. No name reads 0 and is not outside.
    let stray = lists.positions("gamma", Some("north"), &labels(&[]));
    assert_eq!((stray.engine_kind, stray.zone, stray.labels), (0, 0, 0));
    assert_eq!(lists.outside("gamma", Some("north")), (true, true));
    for zone in [None, Some("")] {
        assert_eq!(
            lists.positions("", zone, &labels(&[])),
            ViewListPositions::default()
        );
        assert_eq!(lists.outside("", zone), (false, false));
    }
    // The narrow reader answers its two bits apart, the family's first.
    assert_eq!(lists.outside("gamma", Some("west")), (true, false));
    assert_eq!(lists.outside("beta", Some("north")), (false, true));
    // No list: every worker reads 0 and none is outside.
    let none = AppliedSpec::validate(&spec_with_view("{}")).expect("the document validates");
    assert!(none.lists().is_empty() && AppliedSpec::unbound().lists().is_empty());
    let read = none.lists().positions("beta", Some("west"), &held);
    assert_eq!(read, ViewListPositions::default());
    assert_eq!(none.lists().outside("beta", Some("west")), (false, false));
    // Lists name a family or a zone, or neither: label selectors alone
    // name neither, and so does no list.
    assert!(lists.names_a_family_or_zone());
    assert!(!mixed.lists().names_a_family_or_zone());
    assert!(!none.lists().names_a_family_or_zone());
    // A family's position and a zone's are read from their own lists.
    let crossed = lists.positions("alpha", Some("west"), &labels(&[]));
    assert_eq!((crossed.engine_kind, crossed.zone), (1, 2));
}

/// A later spec keeps the stage objects of each profile whose name and
/// text did not change, and builds every other profile's anew. A count
/// of sends stands wherever the standing spec holds one under its
/// settings: whichever of its readers changed, left or came, and where
/// every profile is built anew. A spec that changes `signals` builds
/// every profile anew, and so does one that changes the view's age
/// limit of load reports.
#[cfg(feature = "in-process")]
#[test]
fn a_later_spec_keeps_the_stages_of_a_profile_whose_text_did_not_change() {
    let standing = AppliedSpec::validate(&doc(KEPT)).expect("a valid document");
    type Edit = fn(&mut PolicySpec);
    let filter_of_q: Edit = |spec| {
        let q = spec.profiles.get_mut("q").expect("the profile");
        q.filter.push("healthy".into());
    };
    let pick_of_r: Edit = |spec| {
        let r = spec.profiles.get_mut("r").expect("the profile");
        r.pick = "round-robin".into();
    };
    // The same stages by name under another weight: the text alone moved.
    let weight_of_q: Edit = |spec| {
        let q = spec.profiles.get_mut("q").expect("the profile");
        let score = serde_json::from_str(r#"[{"least-load":{"weight":2}}]"#);
        q.score = score.expect("a score");
    };
    // The first reader of the count goes: `q` keeps the count.
    let without_p: Edit = |spec| {
        spec.profiles.remove("p");
        spec.bindings.remove(0);
    };
    // A later reader of the count goes: `p` keeps the count.
    let without_q: Edit = |spec| {
        spec.profiles.remove("q");
        spec.bindings.remove(1);
    };
    // A reader of the count comes: the others and the count stand.
    let with_s: Edit = |spec| {
        let s = serde_json::from_str(r#"{"score":["least-load"],"pick":"best"}"#);
        spec.profiles.insert("s".into(), s.expect("a profile"));
        let bound = serde_json::from_str(r#"{"match":{"model":"s"},"profile":"s"}"#);
        spec.bindings.insert(0, bound.expect("a binding"));
    };
    let view: Edit = |spec| spec.view.max_report_age_ms = Some(900);
    let signals: Edit = |spec| {
        let signal = serde_json::from_str(r#"{"unit":"tokens"}"#);
        spec.signals
            .insert("free".into(), signal.expect("a signal"));
    };
    // The edit, the profiles kept and whether the count is.
    let cases: [(Edit, [bool; 3], bool); 9] = [
        (|_| {}, [true; 3], true),
        (filter_of_q, [true, false, true], true),
        (weight_of_q, [true, false, true], true),
        (pick_of_r, [true, true, false], true),
        (without_p, [false, true, true], true),
        (without_q, [true, false, true], true),
        (with_s, [true; 3], true),
        (view, [false; 3], true),
        (signals, [false; 3], true),
    ];
    for (at, (edit, profiles, count)) in cases.into_iter().enumerate() {
        let mut later = doc(KEPT);
        edit(&mut later);
        let mut next = AppliedSpec::validate(&later).expect("a valid document");
        next.keep_from(&standing);
        assert_eq!(kept(&next, &standing), (profiles, count), "case {at}");
    }
}

/// A later spec whose view differs in its header list alone keeps its
/// profiles, however the list changed: it grew, it shrank, or it
/// changed inside. So does one whose view differs in its routing key
/// alone: a host reads both for a request, and no stage is built from
/// either. Each other field of the view but its priority table, changed
/// alone, builds every profile anew, beside the same header list and
/// beside another.
#[cfg(feature = "in-process")]
#[test]
fn a_view_that_differs_in_its_header_list_alone_keeps_every_profile() {
    let listing = |headers: &[&str]| {
        let mut spec = doc(KEPT);
        spec.view.headers = headers.iter().map(|name| (*name).to_owned()).collect();
        spec
    };
    let applied = |spec: &PolicySpec| AppliedSpec::validate(spec).expect("a valid document");
    // The standing list and the later one.
    let lists: [(&[&str], &[&str]); 9] = [
        (&["x-a"], &["x-a"]),
        (&["x-a"], &["x-a", "x-b"]),
        (&["x-a", "x-b"], &["x-a"]),
        (&[], &["x-a"]),
        (&["x-a"], &[]),
        (&["x-a", "x-b"], &["x-b", "x-a"]),
        (&["x-a", "x-b"], &["x-b"]),
        (&["x-b"], &["x-a", "x-b"]),
        (&["x-a", "x-b"], &["x-a", "x-c"]),
    ];
    for (at, (stood, later)) in lists.into_iter().enumerate() {
        let standing = applied(&listing(stood));
        let mut next = applied(&listing(later));
        next.keep_from(&standing);
        assert_eq!(kept(&next, &standing), ([true; 3], true), "lists {at}");
    }
    // The routing key alone: named, changed and left out again.
    let keyed = |sources: &str| {
        let mut spec = listing(&["x-a"]);
        let block = format!(r#"{{"sources":[{sources}]}}"#);
        spec.view.routing_key = Some(serde_json::from_str(&block).expect("a routing key"));
        spec
    };
    let plain = listing(&["x-a"]);
    let by_header = keyed(r#"{"header":"x-a"}"#);
    let by_id = keyed(r#"{"header":"x-a"},{"rid":true}"#);
    let keys = [(&plain, &by_header), (&by_header, &by_id), (&by_id, &plain)];
    for (at, (stood, later)) in keys.into_iter().enumerate() {
        let standing = applied(stood);
        let mut next = applied(later);
        next.keep_from(&standing);
        assert_eq!(kept(&next, &standing), ([true; 3], true), "keys {at}");
    }
    // Each other field of the view but its priority table, changed alone.
    type Edit = fn(&mut ViewSpec);
    let fields: [Edit; 7] = [
        |view| view.block_size = Some(32),
        |view| view.boundaries = vec![64],
        |view| view.max_block_hashes = 512,
        |view| view.max_report_age_ms = Some(900),
        |view| view.labels = vec!["tier".to_owned()],
        |view| view.zones = vec!["east".to_owned()],
        |view| view.engines = vec!["alpha".to_owned()],
    ];
    let standing = applied(&listing(&["x-a"]));
    for (at, edit) in fields.into_iter().enumerate() {
        for later in [&["x-a"][..], &["x-b", "x-a"]] {
            let mut other = listing(later);
            edit(&mut other.view);
            let mut next = applied(&other);
            next.keep_from(&standing);
            // Every profile anew: the count of sends goes on.
            let anew = ([false; 3], true);
            assert_eq!(kept(&next, &standing), anew, "field {at} beside {later:?}");
        }
    }
    // A list that keeps its count and changes a name builds anew too: each
    // of the four other lists is compared by what it holds.
    let full = |edit: Edit| {
        let mut spec = listing(&["x-a"]);
        spec.view.boundaries = vec![64];
        spec.view.labels = vec!["tier".to_owned()];
        spec.view.zones = vec!["east".to_owned()];
        spec.view.engines = vec!["alpha".to_owned()];
        edit(&mut spec.view);
        spec
    };
    let swaps: [Edit; 4] = [
        |view| view.boundaries = vec![128],
        |view| view.labels = vec!["rank".to_owned()],
        |view| view.zones = vec!["west".to_owned()],
        |view| view.engines = vec!["beta".to_owned()],
    ];
    let standing = applied(&full(|_| {}));
    for (at, swap) in swaps.into_iter().enumerate() {
        let mut next = applied(&full(swap));
        next.keep_from(&standing);
        assert_eq!(kept(&next, &standing), ([false; 3], true), "swap {at}");
    }
}

/// A later spec whose view differs in its priority table alone keeps its
/// profiles too, whichever word of the table changed: no stage is built
/// from the table.
#[cfg(feature = "in-process")]
#[test]
fn a_view_that_differs_in_its_priority_table_alone_keeps_every_profile() {
    let applied = |spec: &PolicySpec| AppliedSpec::validate(spec).expect("a valid document");
    let standing = applied(&doc(KEPT));
    type Edit = fn(&mut crate::document::PrioritySpec);
    let edits: [Edit; 3] = [
        |priority| priority.header = "x-importance".to_owned(),
        |priority| {
            priority.values.insert("rush".to_owned(), 25);
        },
        |priority| priority.default = -1,
    ];
    for (at, edit) in edits.into_iter().enumerate() {
        let mut later = doc(KEPT);
        edit(&mut later.view.priority);
        let mut next = applied(&later);
        next.keep_from(&standing);
        assert_eq!(kept(&next, &standing), ([true; 3], true), "edit {at}");
    }
}

/// Three profiles for a case of the keep: `p` and `q` read one count of
/// sends, and `r` reads none.
#[cfg(feature = "in-process")]
const KEPT: &str = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"},"r":{"pick":"random"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"n"},"profile":"q"},{"match":{"model":"*"},"profile":"r"}]}"#;

/// Which of [`KEPT`]'s three profiles `next` holds as `standing`'s own
/// objects, each found by its name, and whether its first count of
/// sends is `standing`'s.
#[cfg(feature = "in-process")]
fn kept(next: &AppliedSpec, standing: &AppliedSpec) -> ([bool; 3], bool) {
    let (new, old) = (next.engine(), standing.engine());
    let named = |engine: &Engine, name: &str| {
        let mut profiles = engine.profiles().iter();
        profiles.find(|profile| profile.name == name).cloned()
    };
    let same = |name| match (named(new, name), named(old, name)) {
        (Some(new), Some(old)) => Arc::ptr_eq(&new, &old),
        _ => false,
    };
    let count = Arc::ptr_eq(&new.sent_credits[0], &old.sent_credits[0]);
    (["p", "q", "r"].map(same), count)
}

/// The keep stands between two specs validated over the stock table,
/// or over one table of a host's own as it stood at both validations.
/// Two tables of a host that hold the same names keep no stage, and
/// neither does one table that took a stage between the two. The count
/// of sends goes on across each: no stage builds it.
#[cfg(feature = "in-process")]
#[test]
fn stages_are_kept_over_the_stock_table_or_one_table_as_it_stood() {
    let own = || {
        let mut own = StageRegistry::builtin();
        let added = own.filter("guest", || Box::new(ReadsHashes("guest")));
        added.expect("a free name");
        own
    };
    let over = |stages: &StageRegistry| {
        let spec = AppliedSpec::validate_in(&doc(KEPT), stages, &[]);
        spec.expect("a valid document")
    };
    let all = ([true; 3], true);
    let none = ([false; 3], true);
    let keeps = |standing: &AppliedSpec, stages: &StageRegistry| {
        let mut next = over(stages);
        next.keep_from(standing);
        kept(&next, standing)
    };
    // Two stock tables, each built for its validation.
    let stock = over(&StageRegistry::builtin());
    assert_eq!(keeps(&stock, &StageRegistry::builtin()), all);
    // One table of a host's own, at two validations.
    let mut table = own();
    let hosted = over(&table);
    assert_eq!(keeps(&hosted, &table), all);
    // The stock table behind a host's, and another table of the host's
    // under the same names.
    assert_eq!(keeps(&hosted, &StageRegistry::builtin()), none);
    assert_eq!(keeps(&hosted, &own()), none);
    // The one table again, behind a stage it took since.
    let added = table.filter("late", || Box::new(ReadsHashes("late")));
    added.expect("a free name");
    assert_eq!(keeps(&hosted, &table), none);
}

/// A decision that an in-process front makes stamps the age of a row's
/// report where a stage of its document may read it
/// ([`Engine::reads_report_age`]). Nothing reads one over the stock table,
/// with a host's judge or with none: the stock stages read the sample's
/// instant. A table that holds a stage of a host's own may show it a row
/// whole, so every engine validated over it stamps the age, whether or
/// not its document names that stage.
#[cfg(feature = "in-process")]
#[test]
fn a_reports_age_is_stamped_under_a_table_that_holds_a_hosts_stage() {
    let over = |stages: &StageRegistry| {
        let spec = AppliedSpec::validate_in(&doc(KEPT), stages, &[]);
        spec.expect("a valid document")
    };
    assert!(!over(&StageRegistry::builtin()).engine().reads_report_age());
    let judged = StageRegistry::builtin().judged_by(|_| Ok(()));
    assert!(!over(&judged).engine().reads_report_age());
    let mut own = StageRegistry::builtin();
    let added = own.filter("guest", || Box::new(ReadsHashes("guest")));
    added.expect("a free name");
    assert!(over(&own).engine().reads_report_age());
}

/// A host's judge takes no number ([`StageRegistry::judged_by`]): it
/// builds no stage. A table of the stock stages that holds a judge keeps
/// as the stock table does, behind itself and behind the stock table.
/// One table of a host's own keeps behind itself with a judge handed
/// between its two validations.
#[cfg(feature = "in-process")]
#[test]
fn a_judge_leaves_a_table_under_the_number_it_had() {
    let over = |stages: &StageRegistry| {
        let spec = AppliedSpec::validate_in(&doc(KEPT), stages, &[]);
        spec.expect("a valid document")
    };
    let keeps = |standing: &AppliedSpec, stages: &StageRegistry| {
        let mut next = over(stages);
        next.keep_from(standing);
        kept(&next, standing)
    };
    let all = ([true; 3], true);
    let judged = StageRegistry::builtin().judged_by(|_| Ok(()));
    let standing = over(&judged);
    assert_eq!(keeps(&standing, &judged), all);
    assert_eq!(keeps(&standing, &StageRegistry::builtin()), all);

    let mut own = StageRegistry::builtin();
    let added = own.filter("guest", || Box::new(ReadsHashes("guest")));
    added.expect("a free name");
    let hosted = over(&own);
    let own = own.judged_by(|_| Ok(()));
    assert_eq!(keeps(&hosted, &own), all);
}

/// Each of a table's six adders puts the table under a number of its
/// own. So a table that took a stage by any of them keeps no stage
/// behind the stock table, behind another table under the same names,
/// or behind itself as it stood before a later stage. The count of
/// sends goes on.
#[cfg(feature = "in-process")]
#[test]
fn a_table_goes_under_a_number_of_its_own_by_each_of_its_six_adders() {
    type Add = fn(&mut StageRegistry, &'static str);
    let adders: [(&str, Add); 6] = [
        ("filter", |table, name| {
            let added = table.filter(name, move || Box::new(ReadsHashes(name)));
            added.expect("a free name");
        }),
        ("filter_with", |table, name| {
            let added = table.filter_with(name, move |_| Ok(Box::new(ReadsHashes(name))));
            added.expect("a free name");
        }),
        ("scorer", |table, name| {
            let added = table.scorer(name, move || Box::new(ReadsHashes(name)));
            added.expect("a free name");
        }),
        ("scorer_with", |table, name| {
            let added = table.scorer_with(name, move |_| Ok(Box::new(ReadsHashes(name))));
            added.expect("a free name");
        }),
        ("picker", |table, name| {
            let added = table.picker(name, move || Box::new(ReadsHashes(name)));
            added.expect("a free name");
        }),
        ("picker_with", |table, name| {
            let added = table.picker_with(name, move |_| Ok(Box::new(ReadsHashes(name))));
            added.expect("a free name");
        }),
    ];
    let over = |stages: &StageRegistry| {
        let spec = AppliedSpec::validate_in(&doc(KEPT), stages, &[]);
        spec.expect("a valid document")
    };
    let (all, none) = (([true; 3], true), ([false; 3], true));
    let keeps = |standing: &AppliedSpec, stages: &StageRegistry| {
        let mut next = over(stages);
        next.keep_from(standing);
        kept(&next, standing)
    };
    for (adder, add) in adders {
        let own = || {
            let mut own = StageRegistry::builtin();
            add(&mut own, "guest");
            own
        };
        let mut table = own();
        let hosted = over(&table);
        assert_eq!(keeps(&hosted, &table), all, "{adder}: the one table");
        let stock = StageRegistry::builtin();
        assert_eq!(keeps(&hosted, &stock), none, "{adder}: the stock table");
        assert_eq!(keeps(&hosted, &own()), none, "{adder}: another table");
        add(&mut table, "late");
        assert_eq!(keeps(&hosted, &table), none, "{adder}: a stage since");
    }
}

/// A plain factory's every build is held to the name it is registered
/// under: a factory that builds a stage of another name at a later call
/// has its document refused at that validation, by both names. The
/// standing document is as it was: once the factory answers its name
/// again the next validation passes and keeps the standing profile.
#[cfg(feature = "in-process")]
#[test]
fn a_profile_whose_factory_builds_a_stage_of_another_name_is_refused() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    let calls = AtomicUsize::new(0);
    let mut own = StageRegistry::builtin();
    // The registration asks the name once, then each validation builds.
    let added = own.picker("turns", move || {
        let call = calls.fetch_add(1, Relaxed);
        Box::new(ReadsHashes(
            ["turns", "turns", "another", "turns"][call.min(3)],
        ))
    });
    added.expect("a free name");
    let document = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"turns"}}}"#);
    let validated = || AppliedSpec::validate_in(&document, &own, &[]);
    let same = |next: &AppliedSpec, standing: &AppliedSpec| {
        let (new, old) = (next.engine(), standing.engine());
        Arc::ptr_eq(&new.profiles()[0], &old.profiles()[0])
    };
    let standing = validated().expect("a valid document");
    let refused = validated().expect_err("another name");
    let reason = r#"picker registered as "turns" answers the name "another""#;
    assert_eq!(
        refused,
        SpecError::BadStage {
            path: "profiles.p.pick.turns".to_string(),
            reason: reason.to_string(),
        }
    );
    let mut third = validated().expect("the registered name again");
    third.keep_from(&standing);
    assert!(same(&third, &standing), "the same name again: kept");
}

/// A profile is kept only where its stages say of themselves what the
/// standing ones said. A factory that builds, at a later call, a stage
/// that answers otherwise one thing a validation or the engine reads
/// of a stage has its profile built new: the words it takes, the load
/// reports, a need, a mark, its ranks, the rule of its heads, its
/// warm-up ruling, the lifecycle's calls, or no ask for the count of
/// sends. The other reader of its count of sends is kept, and the count
/// with it. The same stage again is kept. A filter of the engine's own
/// type under the guest's name is no such stage: it answers the name
/// `healthy`, and its document is refused.
#[cfg(feature = "in-process")]
#[test]
fn a_profile_whose_factory_builds_a_stage_that_says_otherwise_is_built_new() {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

    use crate::{
        engine::{ScoreSpread, WarmUpRule},
        policies::prefix_hash::HeadRule,
        stages::filters::Healthy,
        tracking::{EventKind, EventSet},
    };

    /// A scorer that says of itself what its factory read at its build.
    #[derive(Debug)]
    struct Says(u8);
    impl Lifecycle for Says {
        fn keeps_loads(&self) -> bool {
            self.0 == 2
        }

        fn needs_lifecycle(&self) -> bool {
            self.0 == 9
        }

        fn hears(&self) -> EventSet {
            let heard = [EventSet::NONE, EventSet::NONE.with(EventKind::Completed)];
            heard[usize::from(self.0 == 1)]
        }
    }
    impl Scorer for Says {
        fn name(&self) -> &'static str {
            "says"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs {
                text: self.0 == 3,
                ..Needs::default()
            }
        }

        fn places_by_key_text(&self) -> bool {
            self.0 == 4
        }

        fn spread(&self) -> ScoreSpread {
            ScoreSpread::Levels(if self.0 == 5 { 0.25 } else { 0.5 })
        }

        fn places_by_heads(&self) -> Option<HeadRule<'_>> {
            let rule = HeadRule {
                depth: 1,
                boundaries: &[],
            };
            (self.0 == 6).then_some(rule)
        }

        fn warm_up_rule(&self) -> Option<WarmUpRule> {
            let rule = WarmUpRule {
                window_micros: 1,
                blocks: 1,
                thin_ratio: 0.5,
            };
            (self.0 == 7).then_some(rule)
        }
    }
    /// A guest filter that keeps the rows `healthy` keeps, under a name
    /// of its own, and is no type of the engine's own.
    #[derive(Debug)]
    struct Wraps(&'static str);
    impl Filter for Wraps {
        fn name(&self) -> &'static str {
            self.0
        }

        fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
            Healthy.keep(facts, row, cx)
        }

        fn refuses_by_reports(&self) -> bool {
            Healthy.refuses_by_reports()
        }

        fn row_wise(&self) -> bool {
            Healthy.row_wise()
        }
    }

    let says = Arc::new(AtomicU8::new(u8::MAX));
    let (scorer, filter) = (Arc::clone(&says), Arc::clone(&says));
    let mut own = StageRegistry::builtin();
    // The guest asks its build for the profile's count of sends, but at
    // the last turn.
    let added = own.scorer_with("says", move |build| {
        let said = scorer.load(Relaxed);
        if said != 10 {
            let _count = build.dispatch_credit();
        }
        Ok(Box::new(Says(said)))
    });
    added.expect("a free name");
    // The registration asks the name once, and each validation again:
    // `guest`. At 8 the factory builds the engine's own type, which
    // names itself `healthy`.
    let added = own.filter("guest", move || match filter.load(Relaxed) {
        8 => Box::new(Healthy),
        _ => Box::new(Wraps("guest")),
    });
    added.expect("a free name");
    // `p` and `q` read one count of sends, and `p` holds the guests.
    let document = doc(
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"filter":["guest"],"score":["says"],"pick":"best"},"q":{"score":["least-load"],"pick":"best"}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#,
    );
    let validated = || AppliedSpec::validate_in(&document, &own, &[]);
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    let all = ([true, true, false], true);
    let beside = ([false, true, false], true);
    let turns = [
        (1, "other words"),
        (2, "load reports"),
        (3, "another need"),
        (4, "another mark"),
        (5, "other ranks"),
        (6, "a rule of heads"),
        (7, "a warm-up ruling"),
        (9, "the lifecycle's calls"),
        (10, "no ask for the count"),
    ];
    for (other, what) in turns {
        says.store(0, Relaxed);
        let standing = validated().expect("a valid document");
        let lease = crate::tracking::Lease::default();
        let engine = standing.engine();
        engine.on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
        says.store(other, Relaxed);
        let mut next = validated().expect("a valid document");
        next.keep_from(&standing);
        assert_eq!(kept(&next, &standing), beside, "{what}: `p` alone anew");
        next.engine().succeed(standing.engine());
        let held = next.engine().sent_credits[0].credits().held(worker);
        assert_eq!(held, 1, "{what}: the count stands with its send");
        let mut third = validated().expect("a valid document");
        third.keep_from(&next);
        assert_eq!(kept(&third, &next), all, "{what}: the same stage again");
    }
    // The engine's own filter under the guest's name: nothing is built
    // to keep or to build anew.
    says.store(8, Relaxed);
    let refused = validated().expect_err("another name");
    assert_eq!(
        refused.to_string(),
        r#"profiles.p.filter[0].guest: filter registered as "guest" answers the name "healthy""#
    );
}

/// A profile is built new where its picker says another word of its
/// turns than the standing one said ([`Picker::takes_turns`]). The engine
/// answers a request from the word its build read of the picker, so a
/// picker kept from the engine before is one that said the same: the
/// table says the picker in force. The same word again is kept.
#[cfg(feature = "in-process")]
#[test]
fn a_profile_whose_picker_says_another_word_of_its_turns_is_built_new() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    /// A picker that says of its turns what its factory read at its
    /// build, and draws nothing first: no mark of its profile holds the
    /// word.
    #[derive(Debug)]
    struct Turns(bool);
    impl Lifecycle for Turns {}
    impl Picker for Turns {
        fn name(&self) -> &'static str {
            "turns"
        }

        fn takes_turns(&self) -> bool {
            self.0
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }
    }

    let says = Arc::new(AtomicBool::new(true));
    let read = Arc::clone(&says);
    let mut own = StageRegistry::builtin();
    let added = own.picker("turns", move || Box::new(Turns(read.load(Relaxed))));
    added.expect("a free name");
    let document = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"turns"}}}"#);
    let validated = || AppliedSpec::validate_in(&document, &own, &[]).expect("a valid document");
    let same = |next: &AppliedSpec, standing: &AppliedSpec| {
        let (new, old) = (next.engine(), standing.engine());
        Arc::ptr_eq(&new.profiles()[0], &old.profiles()[0])
    };
    let standing = validated();
    let mut again = validated();
    again.keep_from(&standing);
    assert!(same(&again, &standing), "the same word: kept");
    says.store(false, Relaxed);
    let mut next = validated();
    next.keep_from(&standing);
    assert!(!same(&next, &standing), "another word of its turns: anew");
    let mut third = validated();
    third.keep_from(&next);
    assert!(same(&third, &next), "the same word again: kept");
}

/// A profile is built new where a stage of it says another word of what
/// it reads of a request than the standing one said
/// ([`Scorer::reads_request`]). The engine answers a place from the word
/// its build read of the stages, so a stage kept from the engine before
/// is one that said the same: the table says the stage in force. The
/// same word again is kept.
#[cfg(feature = "in-process")]
#[test]
fn a_profile_whose_scorer_says_another_word_of_what_it_reads_is_built_new() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    use crate::engine::framework::AloneAsks;

    /// A scorer that says of what it reads of a request what its factory
    /// read at its build, and scores row by row under a picker that draws.
    #[derive(Debug)]
    struct Reads(bool);
    impl Lifecycle for Reads {}
    impl Scorer for Reads {
        fn name(&self) -> &'static str {
            "reads"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn reads_request(&self) -> bool {
            self.0
        }
    }

    let says = Arc::new(AtomicBool::new(false));
    let read = Arc::clone(&says);
    let mut own = StageRegistry::builtin();
    let added = own.scorer("reads", move || Box::new(Reads(read.load(Relaxed))));
    added.expect("a free name");
    // The stock two draws over the guest's scores, bound to every model.
    let mut document = PolicySpec::preset("power_of_two").expect("a preset of this build");
    let profile = document.profiles.get_mut("power_of_two");
    profile.expect("the preset's profile").score = vec!["reads".into()];
    let validated = || AppliedSpec::validate_in(&document, &own, &[]).expect("a valid document");
    let same = |next: &AppliedSpec, standing: &AppliedSpec| {
        let (new, old) = (next.engine(), standing.engine());
        Arc::ptr_eq(&new.profiles()[0], &old.profiles()[0])
    };
    // What the short path is answered of the place: the table's word.
    let word = |spec: &AppliedSpec| {
        let place = spec.engine().alone_for("m", Phase::Single);
        place.map(|(_, asks)| asks)
    };
    let standing = validated();
    assert_eq!(word(&standing), Some(AloneAsks::Bare), "no stage reads");
    let mut again = validated();
    again.keep_from(&standing);
    assert!(same(&again, &standing), "the same word: kept");
    says.store(true, Relaxed);
    let mut next = validated();
    next.keep_from(&standing);
    assert!(
        !same(&next, &standing),
        "another word of what it reads: anew"
    );
    assert_eq!(word(&next), None, "the table says the stage in force");
    let mut third = validated();
    third.keep_from(&next);
    assert!(same(&third, &next), "the same word again: kept");
}

/// A spec that keeps one count of sends and builds a second, under
/// settings no standing count has, counts a send behind it once in
/// each. The count kept is the standing object: it takes nothing over.
/// The count built beside it takes a copy of the send the kept one
/// holds and shares none of its entries.
#[cfg(feature = "in-process")]
#[test]
fn a_count_built_beside_a_count_kept_takes_a_copy_of_its_sends() {
    let one =
        r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"}}}"#;
    let two = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"score":["least-load"],"pick":"best"},"q":{"score":["least-load"],"pick":"best","sent_ttl_ms":43}},"bindings":[{"match":{"model":"m"},"profile":"p"},{"match":{"model":"*"},"profile":"q"}]}"#;
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    let send = |spec: &AppliedSpec| {
        let lease = crate::tracking::Lease::default();
        spec.engine()
            .on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
    };
    let standing = AppliedSpec::validate(&doc(one)).expect("a valid document");
    send(&standing);
    let mut next = AppliedSpec::validate(&doc(two)).expect("a valid document");
    next.keep_from(&standing);
    next.engine().succeed(standing.engine());
    send(&next);
    let counts = &next.engine().sent_credits;
    let kept = Arc::ptr_eq(&counts[0], &standing.engine().sent_credits[0]);
    assert!(kept, "the count of `p` is the standing one");
    let held: Vec<_> = counts
        .iter()
        .map(|count| count.credits().held(worker))
        .collect();
    assert_eq!(held, [2, 2], "each send once in each count");
}

/// A count built beside a reader kept follows the standing one. The
/// engine goes on with the standing count, a send behind the keep is
/// counted once, and a worker first heard there stands once, for the
/// reader kept and for the reader built new.
#[cfg(feature = "in-process")]
#[test]
fn a_count_built_beside_a_reader_kept_follows_the_standing_one() {
    let send = |spec: &AppliedSpec, worker: u64| {
        let target = crate::engine::Target {
            id: crate::engine::WorkerId(worker),
            ..Default::default()
        };
        let lease = crate::tracking::Lease::default();
        spec.engine()
            .on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
    };
    let standing = AppliedSpec::validate(&doc(KEPT)).expect("a valid document");
    send(&standing, 7);
    // The text of `q` moves: it is built new beside `p`, which is kept.
    let mut later = doc(KEPT);
    let q = later.profiles.get_mut("q").expect("the profile");
    q.filter.push("healthy".into());
    let mut next = AppliedSpec::validate(&later).expect("a valid document");
    let built = Arc::clone(&next.engine().sent_credits[0]);
    next.keep_from(&standing);
    next.engine().succeed(standing.engine());
    let own = &next.engine().sent_credits[0];
    let stands = Arc::ptr_eq(own, &standing.engine().sent_credits[0]);
    assert!(stands, "the engine goes on with the standing count");
    assert!(!Arc::ptr_eq(own, &built), "the count built is in no list");
    send(&next, 9);
    let held = |count: &DispatchCredit| {
        [7, 9].map(|worker| count.credits().held(crate::engine::WorkerId(worker)))
    };
    assert_eq!(held(&built), [1, 1], "read through the count built");
    assert_eq!(held(own), [1, 1], "each send once");
}

/// Each later spec adds a reader of the one count. The count each
/// build made follows the first spec's count, and no chain of them
/// grows: every reader reads the first count's own entries, and a
/// worker first heard behind the third spec stands once.
#[cfg(feature = "in-process")]
#[test]
fn a_count_followed_across_three_specs_is_one_set_of_entries() {
    let with = |names: &str| {
        let profile = r#"{"score":["least-load"],"pick":"best"}"#;
        let named = |name: char| format!(r#""{name}":{profile}"#);
        let bound = |name: char| format!(r#"{{"match":{{"model":"{name}"}},"profile":"{name}"}}"#);
        let profiles: Vec<String> = names.chars().map(named).collect();
        let bindings: Vec<String> = names.chars().map(bound).collect();
        let (profiles, bindings) = (profiles.join(","), bindings.join(","));
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{{profiles}}},"bindings":[{bindings}]}}"#
        );
        AppliedSpec::validate(&doc(&text)).expect("a valid document")
    };
    let first = with("p");
    let mut second = with("pq");
    let built_second = Arc::clone(&second.engine().sent_credits[0]);
    second.keep_from(&first);
    second.engine().succeed(first.engine());
    let mut third = with("pqs");
    let built_third = Arc::clone(&third.engine().sent_credits[0]);
    third.keep_from(&second);
    third.engine().succeed(second.engine());
    let worker = crate::engine::WorkerId(9);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    let lease = crate::tracking::Lease::default();
    let engine = third.engine();
    engine.on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
    let leader = &first.engine().sent_credits[0];
    assert!(
        Arc::ptr_eq(leader, &engine.sent_credits[0]),
        "the engine's own"
    );
    for count in [leader, &built_second, &built_third] {
        let entries = std::ptr::eq(count.credits(), leader.credits());
        assert!(entries, "the first count's own entries, by no chain");
        assert_eq!(count.credits().held(worker), 1);
    }
}

/// A count built new under settings no standing count has takes its
/// copy from the counts that stand, kept from an earlier spec or built
/// by the standing one, and shares the entries of none. A send said
/// under the second spec is in each of its counts, and the third
/// spec's new count holds it once.
#[cfg(feature = "in-process")]
#[test]
fn a_count_built_new_takes_its_copy_among_counts_kept_and_counts_built() {
    let spec = |profiles: &[(&str, u32)]| {
        let block = |&(name, ttl): &(&str, u32)| {
            let stages = r#""score":["least-load"],"pick":"best""#;
            format!(r#""{name}":{{{stages},"sent_ttl_ms":{ttl}}}"#)
        };
        let bound = |&(name, _): &(&str, u32)| {
            format!(r#"{{"match":{{"model":"{name}"}},"profile":"{name}"}}"#)
        };
        let blocks: Vec<String> = profiles.iter().map(block).collect();
        let bindings: Vec<String> = profiles.iter().map(bound).collect();
        let (blocks, bindings) = (blocks.join(","), bindings.join(","));
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{{blocks}}},"bindings":[{bindings}]}}"#
        );
        AppliedSpec::validate(&doc(&text)).expect("a valid document")
    };
    let first = spec(&[("a", 40), ("b", 41), ("x", 42)]);
    // `c` reads the count kept for `x`, and `m` a count built new.
    let mut second = spec(&[("a", 40), ("b", 41), ("c", 42), ("m", 43), ("x", 42)]);
    second.keep_from(&first);
    second.engine().succeed(first.engine());
    let worker = crate::engine::WorkerId(7);
    let target = crate::engine::Target {
        id: worker,
        ..Default::default()
    };
    let lease = crate::tracking::Lease::default();
    let standing = second.engine();
    standing.on_dispatched(&lease, &target, crate::tracking::Side::Single, 0);
    // `b` goes, and `m` writes another limit: no standing count has
    // its new count's settings.
    let mut third = spec(&[("a", 40), ("c", 42), ("m", 44), ("x", 42)]);
    third.keep_from(&second);
    third.engine().succeed(standing);
    let entries = |count: &Arc<DispatchCredit>| count.credits().tally.load_full();
    let mut counts = third.engine().sent_credits.iter();
    let new = counts.find(|count| count.settings.ttl_ms == Some(44));
    let new = new.expect("the count under the new limit");
    assert_eq!(new.credits().held(worker), 1, "a copy of the send");
    let own = entries(new);
    let stood = standing.sent_credits.iter().map(entries);
    let shared = stood.filter(|stood| Arc::ptr_eq(stood, &own)).count();
    assert_eq!(shared, 0, "the entries of no standing count");
}

/// The applied document answers a request's key sources from the view's
/// routing key block. Without the block it answers the headers of the
/// binding's sessions rule, or none where the binding has no rule.
#[test]
fn the_applied_document_answers_a_bindings_key_sources() {
    let applied = |text: &str| AppliedSpec::validate(&doc(text)).expect("the document validates");
    let spec = r#"{"apiVersion":"smg.policy/v1","view":{"routing_key":{"sources":[{"header":"x-smg-routing-key"},{"rid":true},{"header":"cookie"}]}},"profiles":{"p":{"pick":"best"}},"bindings":[
            {"match":{"model":"chat/*"},"profile":"p"}]}"#;
    let keyed = applied(spec);
    let key = keyed
        .key_sources_for("chat/a", Phase::Single)
        .expect("the view's sources");
    assert_eq!(
        key.headers().collect::<Vec<_>>(),
        ["x-smg-routing-key", "cookie"]
    );
    assert!(key.reads_rid());

    let ruled = applied(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-session-id","x-tenant-session"]},"profiles":{"p":{"pick":"best"}},"sessions":{"sticky":{"sticky_header":"x-session-id","headers":["x-tenant-session","x-session-id"]}},"bindings":[
                {"match":{"model":"code/*"},"profile":"p","sessions":"sticky"},
                {"profile":"p"}]}"#,
    );
    let rule = ruled
        .key_sources_for("code/a", Phase::Single)
        .expect("the rule's headers");
    assert_eq!(
        rule.headers().collect::<Vec<_>>(),
        ["x-tenant-session", "x-session-id"]
    );
    assert!(!rule.reads_rid());
    assert_eq!(ruled.key_sources_for("other", Phase::Single), None);
    // A rule's own header is on the view's allow-list: its key leaves in
    // the clear.
    let derived = rule
        .derive(|name| (name == "x-session-id").then_some(&b"s-1"[..]), None)
        .expect("a key");
    assert_eq!(derived.key, crate::engine::Identity::plain("s-1"));
    assert!(AppliedSpec::unbound()
        .key_sources_for("chat/a", Phase::Single)
        .is_none());
    // The host reads the request's own id where the view lists it.
    assert!(keyed.reads_request_id());
    assert!(!applied(&spec.replace(r#",{"rid":true}"#, "")).reads_request_id());
    assert!(!ruled.reads_request_id());
    assert!(!AppliedSpec::unbound().reads_request_id());
    // A document that writes no binding is decided under one binding of
    // its one profile, and that binding's requests read the view's block.
    let unwritten = applied(
        r#"{"apiVersion":"smg.policy/v1","view":{"routing_key":{"sources":[{"header":"x-smg-routing-key"},{"rid":true}]}},"profiles":{"p":{"pick":"best"}}}"#,
    );
    let key = unwritten
        .key_sources_for("chat/a", Phase::Single)
        .expect("the view's sources");
    assert_eq!(key.headers().collect::<Vec<_>>(), ["x-smg-routing-key"]);
    assert!(unwritten.reads_request_id());
}

/// The applied document answers a request's key sources by the request
/// too: those of the binding the request's facts resolve to. Under a
/// document that states no request field the two questions answer alike,
/// for every model and phase. Under one a binding of which matches by a
/// fact of the request, the question asked of a model alone answers none
/// for a model whose first binding asks such a fact, where the model's
/// bindings name two keys. The question asked of a request answers by the
/// binding that takes it: here by the prompt's size, read of facts that
/// hold no key. A pair's request and an encode request are answered so at
/// each of their phases, under the rule of the binding that takes them.
#[test]
fn the_applied_document_answers_a_requests_key_sources_by_the_request() {
    /// The headers `sources` read, in order.
    fn headers(sources: Option<&KeySources>) -> Option<Vec<&str>> {
        sources.map(|sources| sources.headers().collect())
    }

    let facts = |model: &'static str, phase, tokens| crate::engine::RequestFacts {
        model,
        phase,
        prompt_tokens: tokens,
        ..Default::default()
    };
    let plain = AppliedSpec::validate(&doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-smg-routing-key"},{"rid":true}]}},"profiles":{"p":{"pick":"best"}},"sessions":{"sticky":{}},"bindings":[
                {"match":{"model":"chat/*"},"profile":"p"},
                {"match":{"model":"code/*"},"profile":"p","sessions":"sticky"},
                {"profile":"p"}]}"#,
    ))
    .expect("the document validates");
    for model in ["chat/a", "code/a", "other"] {
        for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
            let by_model = plain.key_sources_for(model, phase);
            for tokens in [0, 9] {
                let by_request = plain.key_sources_of(&facts(model, phase, tokens));
                assert_eq!(by_request, by_model, "{model} {phase:?} {tokens}");
            }
        }
    }
    let of_code = plain.key_sources_for("code/a", Phase::Single);
    assert_eq!(headers(of_code), Some(vec!["x-smg-routing-key"]));

    // Rules of two keys beside the match: taken over a catalog that says its
    // host keys a request by the request's own binding, and refused over
    // the stock table, which does not say so: by the later binding's rule,
    // with the place of the earlier one.
    let sized = doc(
        r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-talk","x-chat"]},"profiles":{"p":{"pick":"best"}},"sessions":{"talk":{"sticky_header":"x-talk"},"chat":{"sticky_header":"x-chat"}},"bindings":[
                {"match":{"model":"code/*","prompt_tokens":{"min":8}},"profile":"p","sessions":"talk"},
                {"match":{"model":"code/*"},"profile":"p","sessions":"chat"},
                {"profile":"p"}]}"#,
    );
    let refused = AppliedSpec::validate(&sized).err();
    let at = refused.as_ref().map(ToString::to_string);
    assert!(
        matches!(refused, Some(SpecError::NotAlikeInBuild { other: 0, .. })),
        "{at:?}"
    );
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let sized = AppliedSpec::validate_in(&sized, &by_binding, &[]);
    let sized = sized.expect("the document validates over the word");
    let of_model = |model| sized.key_sources_for(model, Phase::Single);
    let of_request = |model, tokens| sized.key_sources_of(&facts(model, Phase::Single, tokens));
    assert_eq!(of_model("code/a"), None, "no one binding answers");
    assert_eq!(headers(of_request("code/a", 8)), Some(vec!["x-talk"]));
    assert_eq!(headers(of_request("code/a", 7)), Some(vec!["x-chat"]));
    // A model whose first binding asks nothing is answered alike by both.
    assert_eq!(of_model("other"), None);
    assert_eq!(of_request("other", 8), None);

    // The two rules of a plan of several sides read different headers.
    // At each phase a pair or an encode request reads the header of
    // the rule its binding names.
    let pair = [Phase::Prefill, Phase::Decode];
    let three = [Phase::Encode, Phase::Prefill, Phase::Decode];
    let plans = [
        ("pd-pair", r#"{"prefill":"p","decode":"p"}"#, &pair[..]),
        (
            "epd",
            r#"{"encode":"p","prefill":"p","decode":"p"}"#,
            &three[..],
        ),
    ];
    for (plan, sides, phases) in plans {
        let keyed = doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-talk","x-chat"]}},"profiles":{{"p":{{"pick":"best"}}}},
                "sessions":{{"talk":{{"sticky_header":"x-talk"}},"chat":{{"sticky_header":"x-chat"}}}},"bindings":[
                {{"match":{{"model":"code/*","prompt_tokens":{{"min":8}}}},"plan":"{plan}","profile":{sides},
                 "sessions":"talk"}},
                {{"match":{{"model":"code/*"}},"plan":"{plan}","profile":{sides},
                 "sessions":"chat"}}]}}"#
        ));
        let refused = AppliedSpec::validate(&keyed).err();
        assert_eq!(
            refused,
            Some(SpecError::NotAlikeInBuild {
                path: "bindings[1].sessions".to_owned(),
                what: "a sessions key chosen by a fact of the request",
                other: 0,
            }),
            "{plan}"
        );
        let keyed = AppliedSpec::validate_in(&keyed, &by_binding, &[]);
        let keyed = keyed.expect("the document validates over the word");
        for &phase in phases {
            let of_request = |tokens| keyed.key_sources_of(&facts("code/a", phase, tokens));
            let at = format!("{plan} {phase:?}");
            assert_eq!(headers(of_request(8)), Some(vec!["x-talk"]), "{at}");
            assert_eq!(headers(of_request(7)), Some(vec!["x-chat"]), "{at}");
        }
    }
}

/// Under a document a binding of which matches by a fact of the request,
/// the question asked of a model alone answers the sources that every
/// binding the model's requests can take names alike. Two bindings of the
/// `code/` models state rules of one header: the stock table takes the
/// document, and the read by the model answers that header at each phase,
/// as the read by each request does. Where the later of the two states no
/// rule the stock table refuses the document, and over a catalog that
/// says its host keys by the binding the read by the model answers none.
/// Two bindings that follow no rule name no key: the stock table takes
/// them, and the read answers none, as before.
#[test]
fn the_applied_document_answers_by_the_model_the_one_key_its_bindings_name() {
    const TALK: &str = r#","sessions":"sticky""#;
    const RULE: &str = r#""sticky":{"sticky_header":"x-talk"}"#;
    /// The headers `sources` read, in order.
    fn headers(sources: Option<&KeySources>) -> Option<Vec<&str>> {
        sources.map(|sources| sources.headers().collect())
    }

    let facts = |phase, tokens| crate::engine::RequestFacts {
        model: "code/a",
        phase,
        prompt_tokens: tokens,
        ..Default::default()
    };
    let spec = |long: &str, rest: &str, rules: &str| {
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-talk"]}},"profiles":{{"p":{{"pick":"best"}}}},"sessions":{{{rules}}},"bindings":[
                {{"match":{{"model":"code/*","prompt_tokens":{{"min":8}}}},"profile":"p"{long}}},
                {{"match":{{"model":"code/*"}},"profile":"p"{rest}}},
                {{"profile":"p"}}]}}"#
        ))
    };
    let one =
        AppliedSpec::validate(&spec(TALK, TALK, RULE)).expect("the stock table takes one key");
    for phase in [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode] {
        let by_model = one.key_sources_for("code/a", phase);
        assert_eq!(headers(by_model), Some(vec!["x-talk"]), "{phase:?}");
        for tokens in [7, 8] {
            let by_request = one.key_sources_of(&facts(phase, tokens));
            assert_eq!(by_request, by_model, "{phase:?} {tokens}");
        }
    }
    assert_eq!(one.key_sources_for("other", Phase::Single), None);

    let alone = spec(TALK, "", RULE);
    let refused = AppliedSpec::validate(&alone).err();
    let at = refused.as_ref().map(ToString::to_string);
    let rule = concat!(
        "bindings[1].sessions: a sessions key chosen by a fact of the request is not in ",
        "this build: it differs from that of bindings[0], which takes requests of the ",
        "same model"
    );
    assert_eq!(at.as_deref(), Some(rule));
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let alone = AppliedSpec::validate_in(&alone, &by_binding, &[]);
    let alone = alone.expect("the document validates over the word");
    assert_eq!(alone.key_sources_for("code/a", Phase::Single), None);
    let long = alone.key_sources_of(&facts(Phase::Single, 8));
    assert_eq!(headers(long), Some(vec!["x-talk"]));
    assert_eq!(alone.key_sources_of(&facts(Phase::Single, 7)), None);

    let none = AppliedSpec::validate(&spec("", "", "")).expect("no rule, as before");
    assert_eq!(none.key_sources_for("code/a", Phase::Single), None);
}

/// A view's routing key or one binding's sessions rule gives requests
/// a key source. A document that names none says so when it is applied,
/// as the generation no document was applied to does.
#[cfg(feature = "in-process")]
#[test]
fn the_applied_document_says_whether_its_requests_have_a_key_source() {
    // `rules` are the document's sticky rules: where it writes one, the
    // last binding names it.
    let applied = |key: &str, rules: &str| {
        let named = if rules.is_empty() {
            ""
        } else {
            r#","sessions":"sticky""#
        };
        AppliedSpec::validate(&doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"headers":["x-talk"]{key}}},"profiles":{{"p":{{"pick":"best"}}}},"sessions":{{{rules}}},"bindings":[
                {{"match":{{"model":"chat/*"}},"profile":"p"}},
                {{"profile":"p"{named}}}]}}"#
        )))
        .expect("the document validates")
    };
    assert!(!applied("", "").names_key_source());
    let keyed = applied(
        r#","routing_key":{"sources":[{"header":"x-smg-routing-key"}]}"#,
        "",
    );
    assert!(keyed.names_key_source());
    assert!(applied("", r#""sticky":{"sticky_header":"x-talk"}"#).names_key_source());
    assert!(!AppliedSpec::unbound().names_key_source());
}

/// A view that names a target gives each binding that source. A document
/// that names none says so, as the generation no document was applied to
/// does.
#[test]
fn the_applied_document_says_whether_the_view_names_a_target() {
    let applied = |sources: &str| {
        AppliedSpec::validate(&doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"routing_key":{{"sources":[{sources}]}}}},"profiles":{{"p":{{"pick":"best"}}}},"bindings":[
                {{"match":{{"model":"chat/*"}},"profile":"p"}},
                {{"profile":"p"}}]}}"#
        )))
        .expect("the document validates")
    };
    assert!(!applied(r#"{"header":"x-smg-routing-key"}"#).names_target());
    let named = applied(r#"{"header":"x-b"},{"header":"x-smg-target-worker","target":true}"#);
    assert!(named.names_target());
    for model in ["chat/a", "other"] {
        let sources = named
            .key_sources_for(model, Phase::Single)
            .expect("the view's sources");
        assert!(sources.names_target(), "{model}");
        assert_eq!(sources.headers().collect::<Vec<_>>(), ["x-b"], "{model}");
    }
    assert!(!AppliedSpec::unbound().names_target());
}

/// A generation limits tokens where an admission that is on writes a limit
/// of `tokens_per_minute`, or of one kind of token. A limit of requests
/// alone is none, and neither is a limit of an admission that no binding
/// names: it is off. A preset's generation says no, as the generation no
/// document was applied to does.
#[test]
fn a_generation_limits_tokens_where_an_admission_that_is_on_writes_such_a_limit() {
    // Each admission beside whether a binding names it: one that a binding
    // names is on.
    let limits = |admissions: &[(&str, bool)]| {
        let (mut listed, mut bindings) = (Vec::new(), Vec::new());
        for (at, (text, named)) in admissions.iter().enumerate() {
            listed.push(format!(r#""a{at}":{text}"#));
            if *named {
                bindings.push(format!(
                    r#"{{"match":{{"model":"m{at}/*"}},"profile":"p","admission":"a{at}"}}"#
                ));
            }
        }
        let (listed, bindings) = (listed.join(","), bindings.join(","));
        limits_tokens(&doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"best"}}}},
                "admissions":{{{listed}}},"bindings":[{bindings}]}}"#
        )))
    };
    let of_tokens = r#"{"rate_limits":[{"requests_per_minute":5},{"tokens_per_minute":9000}]}"#;
    let of_requests = r#"{"rate_limits":[{"requests_per_minute":5}]}"#;
    let off = (r#"{"rate_limits":[{"tokens_per_minute":9000}]}"#, false);
    assert!(limits(&[(of_tokens, true)]));
    assert!(limits(&[(of_requests, true), off, (of_tokens, true)]));
    for kind in ["uncached", "cached", "output"] {
        let of_a_kind = format!(r#"{{"rate_limits":[{{"{kind}_tokens_per_minute":9000}}]}}"#);
        assert!(limits(&[(of_requests, true), (&of_a_kind, true)]), "{kind}");
    }
    assert!(!limits(&[(of_requests, true), off, ("{}", true)]));
    assert!(!limits(&[]));

    let mut preset = PolicySpec::preset("random").expect("a preset of this build");
    preset.generation = 1;
    let applied = AppliedSpec::validate(&preset).expect("the document validates");
    assert!(!applied.limits_tokens());
    assert!(!AppliedSpec::unbound().limits_tokens());
}

/// The word is stored where a generation is made: this one is made of a
/// preset's engine, with the limit written behind the validation.
#[test]
fn a_generation_stores_its_limits_word_where_it_is_made() {
    let mut limited = PolicySpec::preset("random").expect("a preset of this build");
    limited.generation = 1;
    let built = limited.built(&STOCK, &[]).expect("the document validates");
    let digest = limited.digest().expect("the document has a digest");
    let of_tokens = r#"{"rate_limits":[{"tokens_per_minute":9000}]}"#;
    let budget = serde_json::from_str(of_tokens).expect("an admission");
    limited.admissions.insert("budget".to_owned(), budget);
    // A binding names the admission, so it is on.
    let named = serde_json::from_str(r#""budget""#).expect("a binding's word");
    limited.bindings[0].admission = named;
    assert!(AppliedSpec::of(&limited, digest, built).limits_tokens());
}

/// What the bindings say of the overload switch, taken together, is
/// decided when the document is applied. A binding with no block, or a
/// block that names no switch, says on. Every binding off says off, and
/// one word against another says that they differ, whichever comes
/// first. A document with no binding says on, as the generation no
/// document was applied to does. The shed word is not the switch.
#[test]
fn the_applied_document_says_its_bindings_overload_switch_as_one_word() {
    let said = |first: &str, second: &str| {
        AppliedSpec::validate(&doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":["not-overloaded"],"pick":"best"}}}},"bindings":[
                {{"match":{{"model":"chat/*"}},"profile":"p"{first}}},
                {{"profile":"p"{second}}}]}}"#
        )))
        .expect("the document validates")
        .overload_switch()
    };
    let off = r#","overload":{"enabled":false}"#;
    let on = r#","overload":{"enabled":true}"#;
    let sheds = r#","overload":{"shed_when_all_vetoed":true}"#;
    let empty = r#","overload":{}"#;
    for (first, second) in [("", ""), (on, ""), ("", empty), (sheds, on)] {
        assert_eq!(said(first, second), OverloadSwitch::On, "{first} {second}");
    }
    assert_eq!(said(off, off), OverloadSwitch::Off);
    let off_and_sheds = r#","overload":{"enabled":false,"shed_when_all_vetoed":true}"#;
    assert_eq!(said(off, off_and_sheds), OverloadSwitch::Off);
    for (first, second) in [(off, ""), ("", off), (off, on), (sheds, off)] {
        assert_eq!(
            said(first, second),
            OverloadSwitch::Differ,
            "{first} {second}"
        );
    }
    let unbound = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}}}"#);
    let no_binding = AppliedSpec::validate(&unbound).expect("the document validates");
    assert_eq!(no_binding.overload_switch(), OverloadSwitch::On);
    assert_eq!(AppliedSpec::unbound().overload_switch(), OverloadSwitch::On);
}

/// The first binding that says another word than the first one does is
/// handed by its place and its word, and none where the bindings say
/// one word. It is the one reading of the bindings' words: a document
/// has a place to name exactly where its word is that they differ.
#[test]
fn the_first_binding_that_differs_on_the_overload_switch_is_handed_by_its_place() {
    let heads = [
        r#"{"match":{"model":"chat/*"},"profile":"p""#,
        r#"{"match":{"model":"code/*"},"profile":"p""#,
        r#"{"profile":"p""#,
    ];
    let document = |words: [Option<bool>; 3]| {
        let bindings = heads.iter().zip(words).map(|(head, word)| {
            let block = word.map_or_else(String::new, |enabled| {
                format!(r#","overload":{{"enabled":{enabled}}}"#)
            });
            format!("{head}{block}}}")
        });
        let bindings: Vec<_> = bindings.collect();
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"filter":["not-overloaded"],"pick":"best"}}}},"bindings":[{}]}}"#,
            bindings.join(",")
        ))
    };
    let (on, off) = (Some(true), Some(false));
    let cases = [
        ([None, None, None], None),
        ([off, off, off], None),
        ([on, None, on], None),
        ([None, off, off], Some((1, false))),
        ([off, off, None], Some((2, true))),
        ([off, on, None], Some((1, true))),
        ([on, None, off], Some((2, false))),
    ];
    for (words, place) in cases {
        let document = document(words);
        let differs = OverloadSwitch::differs(&document.bindings);
        assert_eq!(differs, place, "{words:?}");
        let applied = AppliedSpec::validate(&document).expect("the document validates");
        let differ = applied.overload_switch() == OverloadSwitch::Differ;
        assert_eq!(differ, place.is_some(), "{words:?}");
    }
    assert_eq!(OverloadSwitch::differs(&[]), None, "no binding");
}

/// The shed word a document's bindings say, taken together, is the
/// document's own answer: the one word where they say one, and else the
/// first binding that says another word than the first one does, by its
/// place and its word. A binding with no block says the block's default,
/// as a block that names no shed word does, and so does a document with
/// no binding. The switch is not the shed word.
#[test]
fn a_document_says_its_bindings_shed_word_or_the_first_binding_that_differs() {
    let heads = [
        r#"{"match":{"model":"chat/*"},"profile":"p""#,
        r#"{"match":{"model":"code/*"},"profile":"p""#,
        r#"{"profile":"p""#,
    ];
    let document = |blocks: [&str; 3]| {
        let bindings = heads.iter().zip(blocks).map(|(head, block)| {
            let block = match block {
                "" => String::new(),
                written => format!(r#","overload":{{{written}}}"#),
            };
            format!("{head}{block}}}")
        });
        let bindings: Vec<_> = bindings.collect();
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"best"}}}},"bindings":[{}]}}"#,
            bindings.join(",")
        ))
    };
    let (sheds, steers) = (
        r#""shed_when_all_vetoed":true"#,
        r#""shed_when_all_vetoed":false"#,
    );
    let off = r#""enabled":false"#;
    let cases = [
        (["", "", ""], Ok(false)),
        ([steers, "", off], Ok(false)),
        ([sheds, sheds, sheds], Ok(true)),
        (["", sheds, sheds], Err((1, true))),
        ([sheds, sheds, ""], Err((2, false))),
        ([sheds, off, ""], Err((1, false))),
        ([steers, "", sheds], Err((2, true))),
    ];
    for (blocks, said) in cases {
        let word = document(blocks).shed_word();
        let word = word.map_err(|differs| (differs.at, differs.word));
        assert_eq!(word, said, "{blocks:?}");
    }
    let unbound = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}}}"#);
    let stock = OverloadSpec::default().shed_when_all_vetoed;
    assert_eq!(unbound.shed_word(), Ok(stock), "no binding");
}

/// The two words of a document's `overload` blocks that a host reads once
/// for its process, in the block's own order: the switch, then the shed
/// word, by the first binding's block or the block's defaults. One walk
/// reads both and names the first binding that says another word than the
/// first one does. So a binding that differs on the shed word alone, ahead
/// of one that differs on the switch, is the one named: the two words'
/// own walks asked in turn would name the later one. A binding that
/// differs on both words is named by its switch. Each word's name is the
/// block's field, as a document spells it.
#[test]
fn a_document_says_its_two_overload_words_or_the_first_binding_that_differs() {
    let heads = [
        r#"{"match":{"model":"chat/*"},"profile":"p""#,
        r#"{"match":{"model":"code/*"},"profile":"p""#,
        r#"{"profile":"p""#,
    ];
    let document = |blocks: [&str; 3]| {
        let bindings = heads.iter().zip(blocks).map(|(head, block)| {
            let block = match block {
                "" => String::new(),
                written => format!(r#","overload":{{{written}}}"#),
            };
            format!("{head}{block}}}")
        });
        let bindings: Vec<_> = bindings.collect();
        doc(&format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"best"}}}},"bindings":[{}]}}"#,
            bindings.join(",")
        ))
    };
    let (sheds, off) = (r#""shed_when_all_vetoed":true"#, r#""enabled":false"#);
    let both = r#""enabled":false,"shed_when_all_vetoed":true"#;
    let stock = OverloadSpec::default();
    let stock = (stock.enabled, stock.shed_when_all_vetoed);
    assert_eq!(stock, (true, false), "the block's defaults");
    let (switch, shed) = (OverloadWord::Enabled, OverloadWord::ShedWhenAllVetoed);
    assert_eq!(switch.name(), "enabled");
    assert_eq!(shed.name(), "shed_when_all_vetoed");
    let cases = [
        (["", "", ""], Ok(stock)),
        ([off, off, off], Ok((false, false))),
        ([both, both, both], Ok((false, true))),
        // The shed word alone ahead of the switch: the earlier is named.
        (["", sheds, off], Err((1, shed, true))),
        (["", off, sheds], Err((1, switch, false))),
        // Both words in one binding: by its switch.
        (["", "", both], Err((2, switch, false))),
        ([both, "", sheds], Err((1, switch, true))),
    ];
    for (blocks, said) in cases {
        let words = document(blocks).overload_words();
        let words = words.map_err(|differs| (differs.at, differs.field, differs.word));
        assert_eq!(words, said, "{blocks:?}");
    }
    let unbound = doc(r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"best"}}}"#);
    assert_eq!(unbound.overload_words(), Ok(stock), "no binding");
}

/// The view's boundaries that lie past the blocks a request is hashed to,
/// ascending, as the view states them. A boundary is keyed by its whole
/// blocks at the document's block size, and it is past where they are more
/// than the view's hashes: with four hashes of 32 tokens, a boundary of
/// 159 tokens holds four whole blocks and is not past, and one of 160
/// holds five and is. A view whose boundaries all lie within names none.
#[cfg(feature = "in-process")]
#[test]
fn a_boundary_is_past_where_its_whole_blocks_are_more_than_the_views_hashes() {
    let mut document = PolicySpec::preset("cache_aware").expect("a preset of this build");
    document.generation = 1;
    document.view.block_size = Some(32);
    document.view.max_block_hashes = 4;
    document.view.boundaries = vec![64, 128, 159, 160, 4096];
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    assert_eq!(applied.boundaries_past_hashes(), [160, 4096]);
    document.view.boundaries = vec![64, 128, 159];
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    assert_eq!(applied.boundaries_past_hashes(), [0_u32; 0]);
}

/// A validated generation carries its document's digest; the unbound
/// start has no document and no digest.
#[test]
fn an_applied_generation_carries_its_documents_digest_and_the_unbound_start_none() {
    let document = PolicySpec::preset("least_load").expect("a preset");
    let applied = AppliedSpec::validate(&document).expect("a preset validates");
    assert_eq!(applied.digest(), Some(document.digest().expect("a digest")));
    assert_eq!(AppliedSpec::unbound().digest(), None);
}

#[test]
fn validate_in_builds_the_registered_scorer_for_a_store_decision() {
    use crate::{
        engine::{Health, PoolFacts, Scratch, WorkerId},
        store::MemoryStore,
    };

    const SCORER: &str = "prefer-idle";

    #[derive(Debug)]
    struct PreferIdle;

    impl Lifecycle for PreferIdle {}

    impl Scorer for PreferIdle {
        fn name(&self) -> &'static str {
            SCORER
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            for (&index, score) in kept.iter().zip(out) {
                *score = if candidates[index as usize].in_flight == 0 {
                    1.0
                } else {
                    0.0
                };
            }
            TieBand::NORMALIZED
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer(SCORER, || Box::new(PreferIdle))
        .expect("a free scorer name");
    let mut document = spec_with_score(&format!(r#""{SCORER}""#));
    document.generation = 43;
    let applied = AppliedSpec::validate_in(&document, &catalog, &[])
        .expect("the registered scorer validates");
    let store = MemoryStore::new();
    store.apply(applied).expect("a newer generation");

    store.deciding(|world| {
        let spec = world.spec();
        let pool = PoolFacts {
            pool_size: 2,
            generation: spec.generation(),
            ..PoolFacts::default()
        };
        let mut scratch = Scratch::new();
        for idle in [0, 1] {
            let row = |position| Candidate {
                position,
                id: WorkerId(137 + u64::from(position)),
                health: Health {
                    healthy: true,
                    ..Health::default()
                },
                in_flight: u32::from(position != idle),
                ..Candidate::default()
            };
            let decision = spec.engine().decide(
                &RequestFacts::default(),
                &pool,
                &[row(0), row(1)],
                &Constraints::default(),
                &mut scratch,
            );
            let targets = &decision.pick().expect("a pick").targets;
            assert_eq!(targets.first().expect("a target").position, idle);
        }
    });
}

#[test]
fn validate_in_refuses_headers_the_host_denies() {
    let document = spec_with_view(r#"{"headers":["x-private-context"]}"#);
    let catalog = StageRegistry::builtin();
    let denied = ["X-Private-Context"];
    let expected = SpecError::DeniedHeader {
        path: "view.headers[0]".into(),
        name: "x-private-context".into(),
    };
    assert!(AppliedSpec::validate_in(&document, &catalog, &[]).is_ok());
    assert_eq!(
        AppliedSpec::validate_in(&document, &catalog, &denied).expect_err("a denied header"),
        expected
    );
    assert_eq!(
        AppliedSpec::validate_with(&document, &denied).expect_err("a denied header"),
        expected
    );
}

#[test]
fn validate_in_preserves_the_stock_generation_digest_and_depth() {
    let mut document = spec_with_score(r#"{"consistent-hash":{"prefix_tokens":143}}"#);
    document.generation = 47;
    let catalog = StageRegistry::builtin();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[])
        .expect("a stock scorer validates in the stock catalog");
    let stock = AppliedSpec::validate_with(&document, &[]).expect("a stock scorer validates");
    let depth = |spec: &AppliedSpec| spec.block_hashes_read(HashKind::Token, 11);
    assert_eq!(applied.generation(), 47);
    assert_eq!(applied.generation(), stock.generation());
    assert_eq!(applied.digest(), Some(document.digest().expect("a digest")));
    assert_eq!(applied.digest(), stock.digest());
    assert_eq!(depth(&applied), 13);
    assert_eq!(depth(&applied), depth(&stock));
}

/// A digest handed on is the generation's, as given: the door's apply
/// digests its document once.
#[cfg(feature = "controller")]
#[test]
fn a_digest_handed_on_is_carried_as_given() {
    let document = PolicySpec::preset("least_load").expect("a preset");
    let handed = PolicySpec::preset("random")
        .expect("a preset")
        .digest()
        .expect("a digest");
    assert_ne!(document.digest(), Ok(handed));
    let applied = AppliedSpec::validate_digested(&document, handed, &StageRegistry::builtin(), &[])
        .expect("a preset validates");
    assert_eq!(applied.digest(), Some(handed));
}

/// A digest handed on moves nothing else of the generation: its pairing
/// mode is the document's, as where the generation digests the document
/// itself.
#[cfg(feature = "controller")]
#[test]
fn a_generation_under_a_handed_digest_takes_its_documents_pairing_mode() {
    let mut document = PolicySpec::preset("least_load").expect("a preset");
    document.plans.pd_pair.pairing = Pairing::Strict;
    let digest = document.digest().expect("a digest");
    let handed = AppliedSpec::validate_digested(&document, digest, &StageRegistry::builtin(), &[])
        .expect("a preset validates");
    assert_eq!(handed.pairing(), Pairing::Strict);
    let own = AppliedSpec::validate(&document).expect("a preset validates");
    assert_eq!(own.pairing(), Pairing::Strict);
}

/// The generation of a profile that a request may name shares the
/// `refusal` blocks of its document's own generation. A named profile
/// rewrites no admission and no binding's admission, so one table serves
/// them all, and no such generation keeps a copy of a block's headers.
#[cfg(feature = "in-process")]
#[test]
fn a_named_profiles_generation_shares_its_documents_refusal_blocks() {
    let document = r#"{
          "apiVersion": "smg.policy/v1",
          "generation": 1,
          "profiles": { "p": { "pick": "random" }, "q": { "pick": "random" } },
          "admissions": { "batch": { "rate_limits": [{
            "requests_per_minute": 600,
            "refusal": { "status": 529, "headers": { "x-busy": "limit" } }
          }] } },
          "bindings": [{ "profile": "p", "admission": "batch", "override": "allowed" }]
        }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .naming_profiles()
        .answering_refusal_blocks();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("it validates");
    // The binding's own profile holds no generation; the other holds one.
    let named = applied.named.iter().filter_map(|named| named.spec.as_ref());
    let shared: Vec<bool> = named
        .map(|spec| Arc::ptr_eq(&spec.refusals, &applied.refusals))
        .collect();
    assert_eq!(shared, [true], "the one other profile's generation");
}
