use std::{ptr, sync::Arc, time::Duration};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    health::overload::OverloadThresholds,
    identity::basic::Worker,
    registry::{Generation, WorkerRegistry},
    test_support::ready_worker,
    worker::WorkerStatus as ObjectStatus,
};

use super::{
    super::{states_on, Generations, Lag},
    election, followed, generations, generations_under, sent, switched, switched_by, yaml, DIFFERS,
};
use crate::{
    document::{
        operator::{
            test_support::{standing, stock},
            DocumentManager, Format, SpecRejected,
        },
        spec::{AppliedSpec, Pairing},
    },
    engine::{framework::admission::edges::tests::logged, view::WorkerId, ListCell, Role},
    service::{controller::Controller, elector::Fence},
    stages::registry::StageRegistry,
    store::{
        pairing::PairingDescriptor, EncodeHandoff, EncodeOffer, MemoryStore, Registrant,
        WorkerFacts, WorkerStatus,
    },
    worker_host::{take_remainders_calls, Members, Objects},
};

#[test]
fn printed_default_single_and_mixed_specs_are_accepted_by_controller() {
    use smg_worker::health::overload::DEFAULT_TOKEN_USAGE_CEILING;

    use crate::document::{
        spec::OVERLOAD_TOKEN_USAGE, OverloadSwitch, PolicySpec, RoutingSettings,
    };

    assert_eq!(
        OVERLOAD_TOKEN_USAGE.to_bits(),
        DEFAULT_TOKEN_USAGE_CEILING.to_bits()
    );
    let plain = RoutingSettings::default()
        .policy_document()
        .expect("default single spec");
    let mixed = RoutingSettings {
        enable_igw: true,
        ..RoutingSettings::default()
    }
    .policy_document()
    .expect("default mixed spec");
    for (label, doc, expected_admissions, expected_switch) in [
        ("single", plain, 0, OverloadSwitch::Off),
        ("mixed", mixed, 1, OverloadSwitch::On),
    ] {
        let printed = serde_yaml::to_string(&doc).expect("prints as YAML");
        let parsed: PolicySpec = serde_yaml::from_str(&printed).expect("reads back");
        assert_eq!(parsed, doc, "{label}");
        assert_eq!(parsed.admissions.len(), expected_admissions, "{label}");
        let store = Arc::new(MemoryStore::new());
        let served = Controller::served_catalog(StageRegistry::builtin());
        let door = Generations::new(Arc::clone(&store), Arc::new(served));
        yaml(&door, printed).unwrap_or_else(|e| panic!("controller refused {label}: {e}"));
        assert_eq!(
            store.with_snapshot(|w| w.spec().overload_switch()),
            expected_switch,
            "{label}"
        );
    }
}

#[test]
fn mixed_igw_spec_scopes_controller_defaults_to_pair_roles_and_keeps_single_overrides() {
    use crate::{
        document::{ConnectionModeSetting, ModeSettings, RoutingSettings},
        store::Overload,
    };

    let store = Arc::new(MemoryStore::new());
    let holder =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START));
    let served = Arc::new(Controller::served_catalog(StageRegistry::builtin()));
    let door = Generations::stating(
        Arc::clone(&store),
        served,
        Arc::clone(&holder),
        None,
        Lag::new(Duration::ZERO).1,
        None,
    );
    let add = |url: &str, role: Role, engine_kind: &str, overload: Overload| {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            role,
            engine_kind: engine_kind.to_owned(),
            models: vec!["m".to_owned()],
            dp_size: 1,
            overload,
            ..WorkerFacts::default()
        };
        holder
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert")
            .id()
    };
    let (encode, prefill, decode) = ("http://e:8000", "http://p:8000", "http://d:8000");
    let (plain, partial, full_own, ext) = (
        "http://s-plain:8000",
        "http://s-part:8000",
        "http://s-full:8000",
        "http://s-ext:8000",
    );
    let partial_override = Overload {
        waiting_requests: Some(4),
        kv_usage_permille: None,
    };
    let full_override = Overload {
        waiting_requests: Some(4),
        kv_usage_permille: Some(700),
    };
    add(encode, Role::Encode, "", Overload::default());
    add(prefill, Role::Prefill, "", Overload::default());
    add(decode, Role::Decode, "", Overload::default());
    add(plain, Role::Single, "", Overload::default());
    add(partial, Role::Single, "", partial_override);
    add(full_own, Role::Single, "", full_override);
    add(ext, Role::Single, "external", Overload::default());

    let (enc_0, pre_0, dec_0, full_0, ext_0) = (
        object(&holder, encode),
        object(&holder, prefill),
        object(&holder, decode),
        object(&holder, full_own),
        object(&holder, ext),
    );
    let apply_settings = |settings: RoutingSettings| {
        let mut doc = settings.policy_document().expect("policy document");
        doc.generation = 0;
        yaml(&door, serde_yaml::to_string(&doc).expect("yaml"))
            .expect("controller accepts document");
    };

    apply_settings(RoutingSettings {
        enable_igw: true,
        ..RoutingSettings::default()
    });
    let none = OverloadThresholds::default();
    let partial_none = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: None,
    };
    let partial_filled = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: Some(0.8),
    };
    let full_expected = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: Some(0.7),
    };
    assert_eq!(stated(&holder, encode), START);
    assert_eq!(stated(&holder, prefill), START);
    assert_eq!(stated(&holder, decode), START);
    assert!(Arc::ptr_eq(&object(&holder, encode), &enc_0));
    assert!(Arc::ptr_eq(&object(&holder, prefill), &pre_0));
    assert!(Arc::ptr_eq(&object(&holder, decode), &dec_0));
    assert_eq!(
        stated(&holder, plain),
        none,
        "plain single worker must not inherit controller defaults on mixed IGW spec"
    );
    assert_eq!(stated(&holder, partial), partial_none);
    assert_eq!(stated(&holder, full_own), full_expected);
    assert!(Arc::ptr_eq(&object(&holder, full_own), &full_0));
    assert_eq!(stated(&holder, ext), none);
    assert!(Arc::ptr_eq(&object(&holder, ext), &ext_0));

    let (late_plain, late_prefill) = ("http://s-late:8000", "http://p-late:8000");
    add(late_plain, Role::Single, "", Overload::default());
    add(late_prefill, Role::Prefill, "", Overload::default());
    assert_eq!(stated(&holder, late_plain), none);
    assert_eq!(stated(&holder, late_prefill), START);

    apply_settings(RoutingSettings {
        enable_igw: true,
        worker_overload_stated: (true, true),
        ..RoutingSettings::default()
    });
    assert_eq!(stated(&holder, plain), START);
    assert_eq!(stated(&holder, late_plain), START);
    assert_eq!(stated(&holder, partial), partial_filled);
    assert_eq!(stated(&holder, prefill), START);
    assert!(Arc::ptr_eq(&object(&holder, prefill), &pre_0));

    apply_settings(RoutingSettings {
        enable_igw: true,
        ..RoutingSettings::default()
    });
    assert_eq!(stated(&holder, plain), none);
    assert_eq!(stated(&holder, partial), partial_none);
    assert!(Arc::ptr_eq(&object(&holder, prefill), &pre_0));

    let plain_off = object(&holder, plain);
    apply_settings(RoutingSettings::default());
    assert_eq!(stated(&holder, encode), none);
    assert_eq!(stated(&holder, prefill), none);
    assert_eq!(stated(&holder, decode), none);
    assert_eq!(stated(&holder, plain), none);
    assert!(Arc::ptr_eq(&object(&holder, plain), &plain_off));
    assert_eq!(stated(&holder, partial), partial_none);
    assert_eq!(stated(&holder, full_own), full_expected);

    apply_settings(RoutingSettings {
        enable_igw: true,
        ..RoutingSettings::default()
    });
    assert_eq!(stated(&holder, encode), START);
    assert_eq!(stated(&holder, prefill), START);
    assert_eq!(stated(&holder, decode), START);
    assert_eq!(stated(&holder, plain), none);
    assert!(Arc::ptr_eq(&object(&holder, plain), &plain_off));

    apply_settings(RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        },
        connection_mode: ConnectionModeSetting::Grpc,
        ..RoutingSettings::default()
    });
    assert_eq!(stated(&holder, prefill), START);
    assert_eq!(stated(&holder, plain), START);

    apply_settings(RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: None,
        },
        connection_mode: ConnectionModeSetting::Http,
        ..RoutingSettings::default()
    });
    assert_eq!(stated(&holder, prefill), START);
    assert_eq!(stated(&holder, plain), START);

    yaml(&door, switched(None, None)).expect("pure single with enabled default");
    assert_eq!(stated(&holder, plain), START);
    assert_eq!(stated(&holder, prefill), START);
}

#[test]
fn standby_follows_mixed_igw_role_scoped_overload_defaults() {
    use crate::{document::RoutingSettings, store::Overload};

    let (_, leader) = generations();
    let mixed = RoutingSettings {
        enable_igw: true,
        ..RoutingSettings::default()
    }
    .policy_document()
    .expect("mixed IGW spec");
    yaml(&leader, serde_yaml::to_string(&mixed).expect("yaml")).expect("leader applies mixed");

    let elector = election();
    let (store, holder, standby) = stating_under(Some(elector.fence()));
    let add = |url: &str, role: Role, overload: Overload| {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            role,
            models: vec!["m".to_owned()],
            dp_size: 1,
            overload,
            ..WorkerFacts::default()
        };
        holder
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert")
            .id()
    };
    let (prefill, plain, own) = ("http://sp:8000", "http://ss:8000", "http://so:8000");
    let own_overload = Overload {
        waiting_requests: Some(5),
        kv_usage_permille: None,
    };
    add(prefill, Role::Prefill, Overload::default());
    let plain_row = add(plain, Role::Single, Overload::default());
    add(own, Role::Single, own_overload);
    let rev = holder.read_row(plain_row).expect("row").revision;
    holder.connect_row(&store, plain_row, rev);
    let pre_before = object(&holder, prefill);

    followed(&standby, &sent(&leader)).expect("standby follows mixed spec");
    assert!(Arc::ptr_eq(&object(&holder, prefill), &pre_before));
    assert_eq!(stated(&holder, prefill), START);
    assert_eq!(stated(&holder, plain), OverloadThresholds::default());
    assert_eq!(
        stated(&holder, own),
        OverloadThresholds {
            waiting_requests: Some(5),
            token_usage: None,
        }
    );
    assert_eq!(told(&store, &holder, plain_row), WorkerStatus::Ready);
}

#[test]
fn a_document_whose_bindings_differ_on_the_overload_switch_is_refused_in_its_words() {
    let (store, door) = generations();
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    yaml(&door, switched(None, None)).expect("no block");
    yaml(&door, switched(Some(true), None)).expect("one word, by a block and by none");
    let own = standing(&store);
    assert_eq!(own.0, 3);

    let refused = yaml(&door, switched(Some(false), None)).expect_err("they differ");
    assert_eq!(refused.to_string(), DIFFERS);
    let SpecRejected::Invalid(invalid) = &refused else {
        panic!("the pass refuses it: {refused:?}");
    };
    assert_eq!(invalid.field_path(), "bindings[1].overload.enabled");
    let refused = yaml(&door, switched(None, Some(false))).expect_err("they differ");
    let other = DIFFERS.replace("true is not the false", "false is not the true");
    assert_eq!(refused.to_string(), other);
    assert_eq!(standing(&store), own, "the standing generation stays");

    let differs = switched(Some(false), None);
    let dry = door.dry_run("", differs.as_bytes(), Format::Yaml);
    let would = dry.expect("no guard").would_run;
    assert_eq!(
        would.map_err(|refused| refused.to_string()),
        Err(DIFFERS.to_owned())
    );
    assert_eq!(standing(&store), own, "a dry run applies nothing");
}

#[test]
fn a_document_that_writes_the_uncached_credit_passes_every_pass_of_a_controllers_door() {
    let credited = |credit: bool| {
        let head = "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    score:\n      - least-load\n";
        let stage = "      - prefix-affinity:\n          spill:\n            uncached_credit: ";
        format!("{head}{stage}{credit}\n    pick: best\nbindings:\n  - profile: p\n")
    };
    let credits =
        |store: &MemoryStore| store.deciding(|world| world.spec().engine().credits_a_remainder());
    let (store, door) = generations();
    yaml(&door, credited(false)).expect("the word off");
    assert!(!credits(&store), "the word off credits nothing");
    let dry = door.dry_run("", credited(true).as_bytes(), Format::Yaml);
    let would = dry.expect("no guard").would_run;
    assert_eq!(would.err().map(|refused| refused.to_string()), None);
    assert!(!credits(&store), "a dry run applies nothing");
    yaml(&door, credited(true)).expect("the credit");
    assert_eq!(standing(&store).0, 2);
    assert!(credits(&store), "a source's hand");

    let (_, leader) = generations();
    yaml(&leader, credited(true)).expect("the credit");
    let elector = election();
    let (store, standby) = generations_under(elector.fence());
    followed(&standby, &sent(&leader)).expect("above the unbound one");
    assert!(credits(&store), "a followed generation");
}

#[test]
fn a_controllers_door_takes_an_admission_with_a_scheduler() {
    let admitting = |size: u16| {
        let head = "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    pick: random\n";
        let lines = "    load_limits:\n      single:\n        - limit: 4\n";
        let room = "          metrics: [{ name: sent.requests }]\n    scheduler:\n";
        let hint = "      retry_after_s: { min: 1, max: 2 }\n      queues:\n";
        let queue = format!("        - priority: -1\n          size: {size}\n");
        let wait = "          timeout_ms: 60000\n";
        let bindings = "bindings:\n  - profile: p\n    admission: batch\n";
        format!("{head}admissions:\n  batch:\n{lines}{room}{hint}{queue}{wait}{bindings}")
    };
    let store = Arc::new(MemoryStore::new());
    let served = Controller::served_catalog(StageRegistry::builtin());
    let door = Generations::new(Arc::clone(&store), Arc::new(served));
    yaml(&door, admitting(4)).expect("an admission with a scheduler");
    let own = standing(&store);

    let dry = door.dry_run("", admitting(8).as_bytes(), Format::Yaml);
    let would = dry.expect("no guard").would_run;
    let would = would.map(|_| ()).map_err(|refused| refused.to_string());
    assert_eq!(would, Ok(()), "the pass takes it");
    assert_eq!(standing(&store), own, "a dry run applies nothing");

    yaml(&door, admitting(8)).expect("an updated admission with a scheduler");
    assert_ne!(
        standing(&store),
        own,
        "the apply runs as a later generation"
    );
}

#[test]
fn a_controllers_door_refuses_peer_reads_whatever_its_catalog_says() {
    let served = Controller::served_catalog(StageRegistry::builtin().naming_peers());
    let door = Generations::new(Arc::new(MemoryStore::new()), Arc::new(served));
    let text = "apiVersion: smg.policy/v1\nindex: {'*': {peer_reads: {}}}\nprofiles: {p: {pick: random}}\n";
    let refused = yaml(&door, text.to_owned()).expect_err("no answer of its carries a peer");
    let refused = refused.to_string();
    assert!(refused.contains("index.*.peer_reads"), "{refused}");
}

#[test]
fn a_controllers_door_accepts_a_shadow_whatever_its_catalog_says() {
    let served = Controller::served_catalog(StageRegistry::builtin().sending_no_copies());
    let door = Generations::new(Arc::new(MemoryStore::new()), Arc::new(served));
    let text = "apiVersion: smg.policy/v1\nview: {labels: [lane=live, lane=trial]}\nprofiles: {p: {pick: random}}\nbindings: [{labels: [lane=live], profile: p, shadow: {labels: [lane=trial]}}]\n";
    yaml(&door, text.to_owned()).expect("the controller places copies of a shadow");
}

#[test]
fn a_controllers_door_accepts_a_load_keeping_shadow_and_refuses_one_without_labels() {
    use crate::{
        document::spec::Needs,
        engine::{
            framework::{Scorer, TieBand},
            view::{Candidate, RequestFacts},
        },
        stages::Lifecycle,
    };

    #[derive(Debug)]
    struct LoadKeeper;

    impl Lifecycle for LoadKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }
    }

    impl Scorer for LoadKeeper {
        fn name(&self) -> &'static str {
            "load-keeper"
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
            Needs::default()
        }
    }

    let mut base = StageRegistry::builtin();
    base.scorer("load-keeper", || Box::new(LoadKeeper))
        .expect("free scorer name");
    let served = Controller::served_catalog(base);
    let store = Arc::new(MemoryStore::new());
    let door = Generations::new(Arc::clone(&store), Arc::new(served));

    let shadowed_keeper = "\
apiVersion: smg.policy/v1
view: { labels: [lane=live, lane=trial] }
profiles:
  plain: { pick: round-robin }
  keeping: { score: [load-keeper], pick: best }
bindings:
  - match: { model: a }
    labels: [lane=live]
    profile: plain
    shadow: { labels: [lane=trial] }
  - match: { model: b }
    labels: [lane=live]
    profile: keeping
    shadow: { labels: [lane=trial] }
";
    yaml(&door, shadowed_keeper.to_owned())
        .expect("keeps_loads stage on a shadowed binding must be accepted");
    assert!(store.deciding(|world| {
        world
            .copies_world()
            .expect("copies world stands")
            .spec()
            .engine()
            .keeps_loads()
    }));

    // A live-only load-keeping binding beside a shadowed plain binding stays valid with no
    // load-keeping stage on the copies engine.
    let live_only_keeper = "\
apiVersion: smg.policy/v1
view: { labels: [lane=live, lane=trial] }
profiles:
  plain: { pick: round-robin }
  keeping: { score: [load-keeper], pick: best }
bindings:
  - match: { model: a }
    labels: [lane=live]
    profile: keeping
  - match: { model: b }
    labels: [lane=live]
    profile: plain
    shadow: { labels: [lane=trial] }
";
    yaml(&door, live_only_keeper.to_owned())
        .expect("live-only load-keeping stage beside a plain shadow remains valid");
    assert!(store.deciding(|world| {
        world.spec().engine().keeps_loads()
            && !world
                .copies_world()
                .expect("copies world stands")
                .spec()
                .engine()
                .keeps_loads()
    }));

    // A shadow with no labels (gateway-only smg.ai/shadow sets) is refused on a controller.
    let no_labels = "\
apiVersion: smg.policy/v1
profiles:
  plain: { pick: round-robin }
bindings:
  - match: { model: \"*\" }
    profile: plain
    shadow: { percent: 10 }
";
    let err = yaml(&door, no_labels.to_owned())
        .expect_err("label-less shadow must be refused on a controller");
    let err = err.to_string();
    assert!(
        err.contains("bindings[0].shadow: a `shadow` with no `labels`"),
        "unexpected error: {err}"
    );
}

const START: OverloadThresholds = OverloadThresholds {
    waiting_requests: Some(8),
    token_usage: Some(0.8),
};

fn stating() -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    stating_under(None)
}

fn stating_under(
    fence: Option<Arc<Fence>>,
) -> (Arc<MemoryStore>, Arc<Objects<Members>>, Generations) {
    let store = Arc::new(MemoryStore::new());
    let holder = Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START);
    let holder = Arc::new(holder);
    let lag = Lag::new(Duration::ZERO).1;
    let door = Generations::stating(
        Arc::clone(&store),
        stock(),
        Arc::clone(&holder),
        fence,
        lag,
        None,
    );
    (store, holder, door)
}

fn register(store: &MemoryStore, holder: &Objects<Members>, url: &str) -> WorkerId {
    let facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let written = holder.upsert(store, facts, Registrant::Control);
    written.expect("the store takes the registration").id()
}

fn told(store: &MemoryStore, holder: &Objects<Members>, row: WorkerId) -> WorkerStatus {
    holder.told_row(store, row).expect("the row").status
}

fn object(holder: &Objects<Members>, url: &str) -> Arc<dyn Worker> {
    holder.registry().get_by_url(url).expect("an object")
}

fn stated(holder: &Objects<Members>, url: &str) -> OverloadThresholds {
    object(holder, url).metadata().overload
}

#[test]
fn an_applied_document_states_its_overload_switch_on_the_holder() {
    let (a, b) = ("http://a:8000", "http://b:8000");
    let none = OverloadThresholds::default();
    let (store, holder, door) = stating();
    let row = register(&store, &holder, a);
    assert_eq!(stated(&holder, a), START, "the unbound start says on");
    let unbound = object(&holder, a);
    yaml(&door, switched(Some(true), None)).expect("one word");
    assert!(Arc::ptr_eq(&object(&holder, a), &unbound));

    // Model a health update that reaches the object before replacement but misses the row.
    unbound.set_status(ObjectStatus::Ready);
    assert_eq!(told(&store, &holder, row), WorkerStatus::Pending);
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    assert_eq!(stated(&holder, a), none, "stated when the apply returns");
    assert_eq!(
        told(&store, &holder, row),
        WorkerStatus::Ready,
        "and settled"
    );
    let off = object(&holder, a);
    assert_eq!(off.status(), ObjectStatus::Ready);
    let other = switched_by("round-robin", Some(false), Some(false));
    yaml(&door, other).expect("off again");
    assert!(Arc::ptr_eq(&object(&holder, a), &off));

    let other = switched_by("round-robin", Some(false), None);
    yaml(&door, other).expect_err("they differ");
    assert!(Arc::ptr_eq(&object(&holder, a), &off));

    yaml(&door, switched(Some(false), Some(false))).expect("off");
    yaml(&door, switched(None, None)).expect("on");
    assert_eq!(stated(&holder, a), START);
    register(&store, &holder, b);
    assert_eq!(stated(&holder, b), START, "built by the word that stands");
    assert_eq!(standing(&store).0, 5);
}

#[test]
fn a_document_past_the_pass_whose_bindings_differ_keeps_the_starts_default() {
    let a = "http://a:8000";
    let none = OverloadThresholds::default();
    let store = Arc::new(MemoryStore::new());
    let holder = Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START);
    let holder = Arc::new(holder);
    let stock_pass = AppliedSpec::validate_digested;
    let door = DocumentManager::validating(Arc::clone(&store), stock(), Vec::new(), stock_pass);
    let entered = states_on(Arc::clone(&holder), None);
    let door = Generations::over(door.telling(entered), None, Lag::new(Duration::ZERO).1);
    register(&store, &holder, a);
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    assert_eq!(stated(&holder, a), none);
    yaml(&door, switched(Some(false), None)).expect("the stock pass takes it");
    assert_eq!(stated(&holder, a), START, "the default is back on");
    let differ = object(&holder, a);
    yaml(&door, switched(None, Some(false))).expect("the other one first");
    assert!(Arc::ptr_eq(&object(&holder, a), &differ), "on stands");
}

#[test]
fn a_followed_generation_states_its_overload_switch_on_the_holder() {
    let a = "http://a:8000";
    let none = OverloadThresholds::default();
    let (_, leader) = generations();
    yaml(&leader, switched(Some(false), Some(false))).expect("every binding off");
    let elector = election();
    let (store, holder, standby) = stating_under(Some(elector.fence()));
    let row = register(&store, &holder, a);
    let revision = holder.read_row(row).expect("the row").revision;
    holder.connect_row(&store, row, revision);
    assert_eq!(told(&store, &holder, row), WorkerStatus::Ready);
    let before = object(&holder, a);
    before.increment_load();
    before.set_status(ObjectStatus::NotReady);
    let id = holder.registry().get_id_by_url(a);
    followed(&standby, &sent(&leader)).expect("above the unbound one");
    let after = object(&holder, a);
    assert!(!Arc::ptr_eq(&before, &after), "laid again");
    assert_eq!(stated(&holder, a), none);
    assert_eq!(holder.registry().get_id_by_url(a), id, "the same id");
    assert_eq!(
        told(&store, &holder, row),
        WorkerStatus::Ready,
        "no row is written"
    );
    assert_eq!((after.status(), after.load()), (ObjectStatus::Ready, 1));
    yaml(&leader, switched(None, None)).expect("a changed document");
    followed(&standby, &sent(&leader)).expect("above the first");
    assert_eq!(stated(&holder, a), START);
}

#[test]
fn a_door_with_no_hook_states_no_word_on_a_holder() {
    let a = "http://a:8000";
    let (store, door) = generations();
    let holder: Objects<Members> =
        Objects::new(Arc::new(WorkerRegistry::new())).with_overload_thresholds(START);
    register(&store, &holder, a);
    yaml(&door, switched(Some(false), Some(false))).expect("every binding off");
    assert_eq!(standing(&store).0, 1);
    assert_eq!(stated(&holder, a), START, "nobody stated the word");
}

fn cell_values(cell: &ListCell) -> usize {
    let shown = format!("{cell:?}");
    let after = shown.split("values: ").nth(1).expect("formatted count");
    let digits = after.split(',').next().expect("count before comma");
    digits.parse().expect("numeric value count")
}

#[test]
fn controller_applies_republish_worker_lists_with_fresh_cells() {
    let a = "http://a:8000";
    let (store, holder, door) = stating();
    register(&store, &holder, a);

    let said = logged(|| {
        for generation in 1..=20 {
            let pick = if generation % 2 == 0 {
                "round-robin"
            } else {
                "random"
            };
            yaml(&door, switched_by(pick, None, None)).expect("applies");
            let world = store.snapshot();
            let model_gen = holder
                .registry()
                .model_generation("m")
                .expect("model generation");
            let global_gen = holder.registry().global_generation();
            let model_lent = holder.lent(&model_gen, Role::Single);
            let global_lent = holder.lent(&global_gen, Role::Single);
            let _ = world.front().members_of(model_lent);
            let _ = world.front().members_of(global_lent);
            assert_eq!(
                cell_values(model_lent.cell),
                1,
                "generation {generation}: model list cell holds one value"
            );
            assert_eq!(
                cell_values(global_lent.cell),
                1,
                "generation {generation}: global list cell holds one value"
            );
        }
    });
    assert_eq!(
        said.lines()
            .filter(|line| line.contains("worker list cell chain holds"))
            .count(),
        0,
        "controller republish emits no chain-growth warning: {said}"
    );
}

fn register_role(
    store: &MemoryStore,
    holder: &Objects<Members>,
    model: &str,
    url: &str,
    role: Role,
) {
    let mut facts = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        role,
        models: vec![model.to_owned()],
        dp_size: 1,
        engine_kind: "vllm".to_owned(),
        ..WorkerFacts::default()
    };
    if matches!(role, Role::Prefill | Role::Decode) {
        facts.pairing = Some(Arc::new(PairingDescriptor {
            transport: Some("t".to_owned()),
            ..PairingDescriptor::default()
        }));
    }
    if matches!(role, Role::Encode | Role::Prefill) {
        facts.encode = EncodeOffer {
            handoff: EncodeHandoff::Rendezvous,
            ..EncodeOffer::default()
        };
    }
    holder
        .upsert(store, facts, Registrant::Control)
        .expect("the store takes the registration");
}

#[test]
fn policy_only_controller_reload_does_not_rescan_fixed_facts() {
    let (store, holder, door) = stating();
    register_role(&store, &holder, "m", "http://single:8000", Role::Single);
    register_role(&store, &holder, "idle", "http://idle:8000", Role::Single);
    // One stray worker per model makes every `Objects::fixed_facts` pass add 1 to `unstated()`.
    assert!(holder
        .registry()
        .register(ready_worker("http://stray-m:8000", "m"))
        .is_some());
    assert!(holder
        .registry()
        .register(ready_worker("http://stray-idle:8000", "idle"))
        .is_some());

    yaml(&door, switched_by("random", None, None)).expect("first policy");
    let gen1 = holder.registry().model_generation("m").expect("model m");
    let global1 = holder.registry().global_generation();
    let idle1 = holder
        .registry()
        .model_generation("idle")
        .expect("idle model");

    let lent1 = holder.lent(&gen1, Role::Single);
    let reach1 = holder.reach(&gen1, Role::Single);
    let ring1 = holder.ring(&gen1, "m");
    let _ = store.snapshot().front().members_of(lent1);
    assert_eq!(holder.unstated(), 1, "one fixed_facts pass for model m");

    let global_lent1 = holder.lent(&global1, Role::Single);
    let _ = store.snapshot().front().members_of(global_lent1);
    assert_eq!(holder.unstated(), 3, "global generation saw both strays");

    yaml(&door, switched_by("round-robin", None, None)).expect("policy-only reload");
    let gen2 = holder.registry().model_generation("m").expect("model m");
    let global2 = holder.registry().global_generation();
    let idle2 = holder
        .registry()
        .model_generation("idle")
        .expect("idle model");
    assert!(!Arc::ptr_eq(&gen1, &gen2));
    assert!(!Arc::ptr_eq(&global1, &global2));
    assert!(!Arc::ptr_eq(&idle1, &idle2));
    assert_eq!(
        holder.unstated(),
        3,
        "publish_again does not scan idle models"
    );

    let lent2 = holder.lent(&gen2, Role::Single);
    let reach2 = holder.reach(&gen2, Role::Single);
    let ring2 = holder.ring(&gen2, "m");
    let global_lent2 = holder.lent(&global2, Role::Single);
    assert_eq!(
        holder.unstated(),
        3,
        "first frame after policy-only reload must not re-run fixed_facts"
    );
    assert!(Arc::ptr_eq(lent1.workers, lent2.workers));
    assert!(ptr::eq(reach1, reach2));
    assert!(ptr::eq(ring1, ring2));
    assert!(Arc::ptr_eq(global_lent1.workers, global_lent2.workers));
    assert!(!ptr::eq(lent1.cell, lent2.cell), "model cell rotated");
    assert!(
        !ptr::eq(global_lent1.cell, global_lent2.cell),
        "global cell rotated"
    );
    let world = store.snapshot();
    let _ = world.front().members_of(lent2);
    let _ = world.front().members_of(global_lent2);
    assert_eq!(cell_values(lent2.cell), 1);
    assert_eq!(cell_values(global_lent2.cell), 1);

    let _ = holder.lent(&idle2, Role::Single);
    assert_eq!(holder.unstated(), 4, "idle model cut only on first ask");

    yaml(&door, switched_by("random", Some(false), Some(false))).expect("switch off");
    assert_eq!(
        holder.unstated(),
        6,
        "overload-switch replacement precomputes model generations while leaving fleet lazy"
    );
    let gen3 = holder.registry().model_generation("m").expect("model m");
    let lent3 = holder.lent(&gen3, Role::Single);
    assert!(!Arc::ptr_eq(lent2.workers, lent3.workers));
    assert_eq!(
        holder.unstated(),
        6,
        "first lent after switch does not rescan"
    );
}

#[test]
fn policy_only_controller_reload_reuses_pd_pairs_and_epd_encode_columns() {
    let (store, holder, door) = stating();
    register_role(&store, &holder, "m", "http://prefill:8000", Role::Prefill);
    register_role(&store, &holder, "m", "http://decode:8000", Role::Decode);
    register_role(&store, &holder, "m", "http://encode:8000", Role::Encode);

    yaml(&door, switched_by("random", None, None)).expect("first policy");
    let gen1 = holder.registry().model_generation("m").expect("model m");
    let _ = take_remainders_calls();
    let pairs1 = holder.pair_classes(&gen1, Pairing::Lenient);
    let encode1 = holder.encode_columns(&gen1);
    assert_eq!(
        take_remainders_calls(),
        2,
        "first pair_classes and encode_columns asks derive via remainders"
    );
    assert_eq!((pairs1.prefills(), pairs1.decodes()), (&[1][..], &[1][..]));
    assert_eq!(encode1.prefill_classes(), [1]);
    let prefill1 = holder.lent(&gen1, Role::Prefill);
    let decode1 = holder.lent(&gen1, Role::Decode);
    let encode_list1 = holder.lent(&gen1, Role::Encode);
    let world1 = store.snapshot();
    for list in [prefill1, decode1, encode_list1] {
        let _ = world1.front().members_of(list);
    }

    yaml(&door, switched_by("round-robin", None, None)).expect("policy-only reload");
    let gen2 = holder.registry().model_generation("m").expect("model m");
    assert!(!Arc::ptr_eq(&gen1, &gen2));
    let pairs2 = holder.pair_classes(&gen2, Pairing::Lenient);
    let encode2 = holder.encode_columns(&gen2);
    assert_eq!(
        take_remainders_calls(),
        0,
        "warmed pair_classes and encode_columns after policy-only reload must not call remainders"
    );
    assert!(
        ptr::eq(pairs1, pairs2),
        "PD pair classes must be reused across policy-only reload without re-running remainders"
    );
    assert!(
        ptr::eq(encode1, encode2),
        "EPD encode columns must be reused across policy-only reload without re-running remainders"
    );

    let prefill2 = holder.lent(&gen2, Role::Prefill);
    let decode2 = holder.lent(&gen2, Role::Decode);
    let encode_list2 = holder.lent(&gen2, Role::Encode);
    let world2 = store.snapshot();
    for (before, after) in [
        (prefill1, prefill2),
        (decode1, decode2),
        (encode_list1, encode_list2),
    ] {
        assert!(Arc::ptr_eq(before.workers, after.workers));
        assert!(!ptr::eq(before.cell, after.cell));
        let _ = world2.front().members_of(after);
        assert_eq!(cell_values(after.cell), 1);
    }

    let strict2 = holder.pair_classes(&gen2, Pairing::Strict);
    assert_eq!(
        take_remainders_calls(),
        1,
        "first Strict ask calls remainders once"
    );
    yaml(&door, switched_by("random", None, None)).expect("second policy-only reload");
    let gen3 = holder.registry().model_generation("m").expect("model m");
    let strict3 = holder.pair_classes(&gen3, Pairing::Strict);
    assert_eq!(
        take_remainders_calls(),
        0,
        "warmed Strict ask after second policy-only reload must not call remainders"
    );
    assert!(ptr::eq(strict2, strict3));

    let worker = Arc::clone(&gen3.members()[0]);
    let cards = vec![ModelCard::new("m"), ModelCard::new("other")];
    assert!(holder.registry().refresh_models(&worker, cards));
    let gen4 = holder.registry().model_generation("m").expect("model m");
    assert!(!ptr::eq(
        pairs2,
        holder.pair_classes(&gen4, Pairing::Lenient)
    ));
    assert!(!ptr::eq(encode2, holder.encode_columns(&gen4)));
    assert_eq!(
        take_remainders_calls(),
        2,
        "card refresh drops shared cut so pairs and encode re-run remainders"
    );
}
