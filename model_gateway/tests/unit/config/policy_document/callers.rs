use smg_grand_central::document::{CanarySpec, ProfileNames};

use super::*;
use crate::observability::logging::test_support::traced_lines_assert;

fn matching(matcher: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"*",{matcher}}},"profile":"p"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    let mut spec: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    if let Some(tenant) = &spec.bindings[0].matcher.tenant {
        spec.tenants.entry(tenant.clone()).or_default();
    }
    spec
}

fn gateway(scheduler: bool, trusts_header: bool) -> RouterConfig {
    let mut config = RouterConfig {
        priority_scheduler_enabled: scheduler,
        ..RouterConfig::default()
    };
    config.tenant_resolution.trust_tenant_header = trusts_header;
    config
}

fn hosted(config: &RouterConfig, spec: &PolicySpec) -> Result<(), SpecError> {
    let stages = config.stage_table(None);
    config.hosted_policy(spec, &stages).map(|_| ())
}

fn refused(field: &str, value: &str, reason: &'static str) -> Result<(), SpecError> {
    Err(SpecError::BadField {
        path: format!("bindings[0].match.{field}"),
        value: value.to_owned(),
        reason,
    })
}

#[test]
fn a_spec_matches_by_a_tenant_key_this_gateway_resolves() {
    for scheduler in [false, true] {
        let config = gateway(scheduler, false);
        for key in ["auth:acme", "ip:10.0.0.1", "anonymous"] {
            let spec = matching(&format!(r#""tenant":"{key}""#));
            assert_eq!(hosted(&config, &spec), Ok(()), "{key}");
        }
    }
    let spec = matching(r#""tenant":"header:acme""#);
    assert_eq!(hosted(&gateway(false, true), &spec), Ok(()));
}

#[test]
fn a_tenant_no_request_resolves_to_is_refused_by_its_path() {
    for key in ["acme", "auth:", "ip:not-an-address", "tenant:acme"] {
        let spec = matching(&format!(r#""tenant":"{key}""#));
        let answer = hosted(&gateway(true, true), &spec);
        assert_eq!(answer, refused("tenant", key, NO_TENANT_KEY), "{key}");
    }
    let spec = matching(r#""tenant":"header:acme""#);
    let answer = hosted(&gateway(true, false), &spec);
    assert_eq!(
        answer,
        refused("tenant", "header:acme", HEADER_KEY_UNTRUSTED)
    );
    let said = answer.expect_err("a refusal").to_string();
    let begins = "bindings[0].match.tenant = header:acme is not a key any request resolves to";
    assert!(said.starts_with(begins), "{said}");
}

#[test]
fn a_priority_match_is_taken_across_any_valid_range_with_the_scheduler_on_or_off() {
    for scheduler in [true, false] {
        let config = gateway(scheduler, false);
        for range in [
            r#"{"min":1}"#,
            r#"{"max":-1}"#,
            r#"{"min":200,"max":900}"#,
            r#"{"min":-700,"max":-100}"#,
            r#"{"min":100,"max":100}"#,
            r#"{"min":201}"#,
            r#"{"max":-101}"#,
            r#"{"min":1,"max":99}"#,
            r#"{"min":-99,"max":-1}"#,
            r#"{"min":25,"max":25}"#,
        ] {
            let spec = matching(&format!(r#""priority":{range}"#));
            assert_eq!(hosted(&config, &spec), Ok(()), "{range}, {scheduler}");
        }
    }
}

fn canary_of(tenants: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"live":{{"filter":["healthy"],"pick":"round-robin"}},
                         "next":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"live",
                          "canary":{{"profile":"next","tenants":{tenants}}}}}]}}"#
    );
    let mut spec: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let canary = spec.bindings[0].canary.as_ref().expect("a canary");
    for tenant in &canary.tenants {
        spec.tenants.entry(tenant.clone()).or_default();
    }
    spec
}

#[test]
fn a_canary_by_tenants_is_held_to_the_keys_this_gateway_resolves() {
    use crate::{
        routers::common::{place_request::Callers, placement::Stated},
        tenant::{RouteRequestMeta, TenantKey},
    };

    let config = gateway(false, false);
    let stages = config.stage_table(None);
    let by_keys = canary_of(r#"["auth:acme","anonymous"]"#);
    let taken = config.hosted_policy(&by_keys, &stages);
    let taken = taken.expect("a canary by tenant keys");
    assert_eq!(taken.engine().asks_of_callers(), (true, false));
    let callers = Callers::default();
    callers.read_spec(&taken);
    let acme = RouteRequestMeta::new(TenantKey::new("auth:acme"));
    let stated = callers.states(Stated::nothing(), Some(&acme));
    let fingerprint = smg_grand_central::engine::fingerprint(b"auth:acme");
    assert_eq!(stated.tenant, fingerprint);

    for (ids, id, reason) in [
        (r#"["auth:acme","acme"]"#, "acme", NO_TENANT_KEY),
        (r#"["header:acme"]"#, "header:acme", HEADER_KEY_UNTRUSTED),
    ] {
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].canary.tenants".to_owned(),
            value: id.to_owned(),
            reason,
        });
        assert_eq!(hosted(&config, &canary_of(ids)), refusal, "{ids}");
    }
    let by_header = canary_of(r#"["header:acme"]"#);
    assert_eq!(hosted(&gateway(false, true), &by_header), Ok(()));

    let stock = config.hosted_policy(&by_keys, &StageRegistry::builtin());
    let (stock, path) = (stock.err(), "bindings[0].canary.tenants");
    assert!(
        matches!(&stock, Some(SpecError::NotInBuild { path: at, .. }) if at == path),
        "{stock:?}"
    );
}

fn decode_canary(mut spec: PolicySpec, by: &str) -> PolicySpec {
    spec.generation = 1;
    let mut next = spec.profiles["decode"].clone();
    next.pick = "random".into();
    spec.profiles.insert("next".to_owned(), next);
    let canary = format!(r#"{{"profile":{{"decode":"next"}},{by}}}"#);
    let canary: CanarySpec = serde_json::from_str(&canary).expect("a canary");
    for tenant in &canary.tenants {
        spec.tenants.entry(tenant.clone()).or_default();
    }
    spec.bindings[0].canary = Some(canary);
    spec
}

fn pair_canary(by: &str) -> PolicySpec {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin");
    decode_canary(spec.expect("presets"), by)
}

fn epd_canary(by: &str) -> PolicySpec {
    let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut spec = decode_canary(spec.expect("presets"), by);
    spec.view.headers.push("x-canary".to_owned());
    spec
}

#[test]
fn a_pairs_canary_by_tenants_is_held_to_the_keys_this_gateway_resolves() {
    let config = gateway(false, false);
    assert_eq!(hosted(&config, &pair_canary(r#""percent":10"#)), Ok(()));

    let stages = config.stage_table(None);
    let by_keys = pair_canary(r#""tenants":["auth:acme","anonymous"]"#);
    let taken = config.hosted_policy(&by_keys, &stages);
    let taken = taken.expect("a pair's canary by tenant keys");
    assert_eq!(taken.engine().asks_of_callers(), (true, false));

    for (ids, id, reason) in [
        (r#"["auth:acme","acme"]"#, "acme", NO_TENANT_KEY),
        (r#"["header:acme"]"#, "header:acme", HEADER_KEY_UNTRUSTED),
    ] {
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].canary.tenants".to_owned(),
            value: id.to_owned(),
            reason,
        });
        let by_ids = pair_canary(&format!(r#""tenants":{ids}"#));
        assert_eq!(hosted(&config, &by_ids), refusal, "{ids}");
    }
}

#[test]
fn an_epd_canary_is_taken_by_a_share_a_header_or_tenant_keys() {
    let config = gateway(false, false);
    for by in [r#""percent":10"#, r#""header":{"name":"x-canary"}"#] {
        assert_eq!(hosted(&config, &epd_canary(by)), Ok(()), "{by}");
    }

    let stages = config.stage_table(None);
    let by_keys = epd_canary(r#""tenants":["auth:acme","anonymous"]"#);
    let taken = config.hosted_policy(&by_keys, &stages);
    let taken = taken.expect("an epd binding's canary by tenant keys");
    assert_eq!(taken.engine().asks_of_callers(), (true, false));

    for (ids, id, reason) in [
        (r#"["auth:acme","acme"]"#, "acme", NO_TENANT_KEY),
        (r#"["header:acme"]"#, "header:acme", HEADER_KEY_UNTRUSTED),
    ] {
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].canary.tenants".to_owned(),
            value: id.to_owned(),
            reason,
        });
        let by_ids = epd_canary(&format!(r#""tenants":{ids}"#));
        assert_eq!(hosted(&config, &by_ids), refusal, "{ids}");
    }

    let mut stray = by_keys;
    let canary = stray.bindings[0].canary.as_mut().expect("the canary");
    let ProfileNames::Sides(sides) = &mut canary.profile else {
        panic!("a pair's canary names its profiles by side");
    };
    sides.insert("decode".to_owned(), "nope".to_owned());
    let answer = hosted(&config, &stray);
    assert!(
        matches!(answer, Err(SpecError::UnknownProfileAt { .. })),
        "{answer:?}"
    );
}

#[test]
fn the_catalog_says_what_this_gateway_states_of_a_caller() {
    let by_size = matching(r#""prompt_tokens":{"min":8}"#);
    let by_band = matching(r#""priority":{"min":1}"#);
    let by_tenant = matching(r#""tenant":"auth:acme""#);
    let checked = |spec: &PolicySpec, stages: &StageRegistry| {
        AppliedSpec::validate_in(spec, stages, &[]).is_ok()
    };
    for scheduler in [false, true] {
        let config = gateway(scheduler, false);
        assert_eq!(hosted(&config, &by_size), Ok(()));
        let stock = StageRegistry::builtin();
        assert!(config.hosted_policy(&by_size, &stock).is_ok());
        assert!(!checked(&by_tenant, &stock));
        assert!(checked(&by_band, &stock));

        let catalog = config.stage_table(None);
        assert!(checked(&by_tenant, &catalog));
        assert!(checked(&by_band, &catalog), "{scheduler}");
    }
}

#[test]
fn an_inverted_priority_range_is_refused_by_the_documents_own_check() {
    for (range, min) in [
        (r#"{"min":200,"max":100}"#, "200"),
        (r#"{"min":2,"max":1}"#, "2"),
    ] {
        let spec = matching(&format!(r#""priority":{range}"#));
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].match.priority.min".to_owned(),
            value: min.to_owned(),
            reason: "at or below max",
        });
        assert_eq!(hosted(&gateway(true, false), &spec), refusal, "{range}");
    }
}

#[test]
fn a_hosts_own_judge_is_asked_ahead_of_the_gateways() {
    let hosts = |spec: &PolicySpec| match spec.generation {
        7 => Err(SpecError::BadField {
            path: "generation".to_owned(),
            value: "7".to_owned(),
            reason: "a number this host runs",
        }),
        _ => Ok(()),
    };
    let config = gateway(true, false);
    let stages = config.stage_table(Some(StageRegistry::builtin().judged_by(hosts)));
    let hosted = |spec: &PolicySpec| config.hosted_policy(spec, &stages).map(|_| ());

    let mut spec = matching(r#""tenant":"auth:acme""#);
    assert_eq!(hosted(&spec), Ok(()));
    spec.generation = 7;
    let said = hosted(&spec).expect_err("the host's refusal").to_string();
    assert_eq!(said, "generation = 7 is not a number this host runs");

    let unresolved = matching(r#""tenant":"acme""#);
    assert_eq!(
        hosted(&unresolved),
        refused("tenant", "acme", NO_TENANT_KEY)
    );
}

#[test]
fn a_pairs_plan_stands_beside_a_single_binding_that_matches_by_a_tenant() {
    let spec = |pairs: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"chat-*","tenant":"auth:acme"}},"profile":"p"}},
                            {{"match":{{"model":"chat-*"}},"profile":"p"}},
                            {{"match":{{"model":"pair-*"{pairs}}},"plan":"pd-pair",
                              "profile":{{"prefill":"p","decode":"p"}}}}]}}"#
        );
        let mut spec: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
        for binding in &spec.bindings {
            if let Some(tenant) = &binding.matcher.tenant {
                spec.tenants.entry(tenant.clone()).or_default();
            }
        }
        spec
    };
    let config = gateway(false, false);
    assert_eq!(hosted(&config, &spec("")), Ok(()));
    assert_eq!(hosted(&config, &spec(r#","tenant":"auth:acme""#)), Ok(()));

    let refusal = SpecError::BadField {
        path: "bindings[2].match.tenant".to_owned(),
        value: "acme".to_owned(),
        reason: NO_TENANT_KEY,
    };
    let unresolved = hosted(&config, &spec(r#","tenant":"acme""#));
    assert_eq!(unresolved, Err(refusal));
}

fn built(config: &RouterConfig) -> PolicySpec {
    let built = config.policy_document().expect("the settings' spec");
    let in_force = config.policy_document_in_force();
    assert_eq!(in_force.as_ref(), Ok(&built), "the spec in force");
    built
}

#[test]
fn a_gateway_at_its_schedulers_defaults_builds_a_spec_with_no_cap() {
    assert!(built(&RouterConfig::default()).tenants.is_empty());
}

#[test]
fn a_default_max_class_of_the_scheduler_is_the_built_specs_cap_for_every_tenant() {
    for (class, number) in [("interactive", 100), ("system", 200), ("bulk", -100)] {
        let config = RouterConfig {
            priority_scheduler_default_max_class: class.to_owned(),
            ..RouterConfig::default()
        };
        let spec = built(&config);
        assert_eq!(spec.tenants.len(), 1, "{class}");
        assert_eq!(spec.tenants["*"].max_priority, Some(number), "{class}");
        assert_eq!(hosted(&config, &spec), Ok(()), "{class}");
    }
}

#[test]
fn a_tenant_of_the_schedulers_file_is_an_entry_of_the_built_spec() {
    let file = tempfile::NamedTempFile::new().expect("a scheduler file");
    let text = "tenant_policies:\n  \"auth:acme\":\n    max_class: interactive\n  \"header:team\":\n    max_class: system\n";
    std::fs::write(file.path(), text).expect("the file's text");
    let config = RouterConfig {
        priority_scheduler_config: Some(file.path().display().to_string()),
        ..RouterConfig::default()
    };
    let spec = built(&config);
    assert_eq!(spec.tenants.keys().collect::<Vec<_>>(), ["*", "auth:acme"]);
    assert_eq!(spec.tenants["*"].max_priority, Some(0));
    assert_eq!(spec.tenants["auth:acme"].max_priority, Some(100));
    assert_eq!(hosted(&config, &spec), Ok(()));

    let mut trusting = config.clone();
    trusting.tenant_resolution.trust_tenant_header = true;
    let spec = built(&trusting);
    assert_eq!(spec.tenants.len(), 3);
    assert_eq!(spec.tenants["*"].max_priority, Some(0));
    assert_eq!(spec.tenants["header:team"].max_priority, Some(200));
    assert_eq!(hosted(&trusting, &spec), Ok(()));
}

#[test]
#[tracing_test::traced_test]
fn a_failed_read_of_the_schedulers_settings_leaves_the_built_spec_without_a_cap() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let gone = dir.path().join("priority-scheduler.yaml");
    let config = RouterConfig {
        priority_scheduler_config: Some(gone.display().to_string()),
        priority_scheduler_default_max_class: "interactive".to_owned(),
        ..RouterConfig::default()
    };
    let spec = config.policy_document().expect("the settings' spec");
    assert!(spec.tenants.is_empty());
    traced_lines_assert(|lines: &[&str]| {
        let said = "the spec built from the routing settings takes no priority cap";
        let warnings = lines
            .iter()
            .filter(|line| line.contains(said))
            .collect::<Vec<_>>();
        match warnings.as_slice() {
            [line] if line.contains("priority_scheduler_config") => Ok(()),
            _ => Err(format!(
                "expected one warning naming the field, got {warnings:?}"
            )),
        }
    });
}

impl RouterConfig {
    pub(crate) fn hosted_policy_with_labels(
        &self,
        labels: &BTreeMap<String, String>,
        generation: u64,
        stages: &StageRegistry,
    ) -> Result<(PolicySpec, AppliedSpec), String> {
        let caps = self.scheduler_caps();
        self.hosted_policy_with_caps(labels, generation, stages, caps.as_ref())
    }
}

#[test]
fn a_rebuilt_spec_holds_the_caps_that_its_maker_read() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("priority-scheduler.yaml");
    let text = "tenant_policies:\n  \"auth:acme\":\n    max_class: bulk\n";
    std::fs::write(&file, text).expect("the file's text");
    let config = RouterConfig {
        priority_scheduler_config: Some(file.display().to_string()),
        ..RouterConfig::default()
    };
    let caps = config.scheduler_caps();
    std::fs::remove_file(&file).expect("the file goes");
    let labels = BTreeMap::from([("llama".to_owned(), "round_robin".to_owned())]);
    let stock = config.stage_table(None);
    let rebuilt = config.hosted_policy_with_caps(&labels, 7, &stock, caps.as_ref());
    let (document, _) = rebuilt.expect("the labelled spec");
    assert_eq!(document.tenants["auth:acme"].max_priority, Some(-100));
    let rebuilt = config.hosted_policy_with_caps(&labels, 8, &stock, None);
    let (document, _) = rebuilt.expect("the labelled spec");
    assert!(document.tenants.is_empty());
}

#[test]
fn a_configuration_takes_the_spec_it_printed_beside_its_own_settings() {
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        priority_scheduler_default_max_class: "interactive".to_owned(),
        ..RouterConfig::default()
    };
    let printed = config.policy_document().expect("the settings' spec");
    assert_eq!(printed.tenants["*"].max_priority, Some(100));
    let fed = RouterConfig {
        policy_spec: Some(printed.clone()),
        ..config.clone()
    };
    let in_force = fed.policy_document_in_force().expect("the same document");
    assert_eq!(in_force.tenants, printed.tenants);
    assert_eq!(in_force.profiles, printed.profiles);

    let mut other = printed;
    other
        .tenants
        .entry("*".to_owned())
        .or_default()
        .max_priority = Some(50);
    let fed = RouterConfig {
        policy_spec: Some(other),
        ..config
    };
    let refused = fed
        .policy_document_in_force()
        .expect_err("another document");
    assert!(refused.to_string().contains("tenants"), "{refused}");
}

#[test]
fn a_spec_rebuilt_for_a_workers_label_keeps_the_schedulers_caps() {
    let config = RouterConfig {
        priority_scheduler_default_max_class: "bulk".to_owned(),
        ..RouterConfig::default()
    };
    let labels = BTreeMap::from([("llama".to_owned(), "round_robin".to_owned())]);
    let stock = config.stage_table(None);
    let rebuilt = config.hosted_policy_with_labels(&labels, 7, &stock);
    let (document, _) = rebuilt.expect("the labelled spec");
    assert_eq!(document.tenants["*"].max_priority, Some(-100));
    let said = config.policy_document_with_labels(&labels);
    let mut said = said.expect("the settings' spec with labels");
    said.generation = 7;
    assert_eq!(document, said);
}

#[test]
#[tracing_test::traced_test]
fn local_flags_and_preset_keep_no_priority_table_while_controller_load_limits_do() {
    use smg_grand_central::engine::InProcess;

    let mut local = RouterConfig {
        worker_overload_stated: (true, true),
        ..RouterConfig::default()
    };
    local.tenant_resolution.tenant_header_name = "x-smg-priority".to_owned();
    let local_stages = local.stage_table(None);

    let flags = local.policy_document().expect("flags document");
    let preset = PolicySpec::preset("round_robin").expect("preset");
    for spec in [&flags, &preset] {
        let taken = local
            .hosted_policy(spec, &local_stages)
            .expect("no priority table, so x-smg-priority stays free for tenants");
        InProcess::warn_of_start(&taken);
    }
    assert!(
        !logs_contain("view.priority"),
        "neither the flags document nor round_robin warns of unclaimed priorities"
    );
    let taken = local
        .hosted_policy(&preset, &local_stages)
        .expect("preset validates");
    assert_eq!(taken.engine().asks_of_callers(), (false, false));

    let mut remote = RouterConfig {
        grand_central_address: Some("127.0.0.1:9".to_owned()),
        ..RouterConfig::default()
    };
    remote.tenant_resolution.tenant_header_name = "x-smg-priority".to_owned();
    let remote_stages = remote.stage_table(None);
    remote
        .hosted_policy(&preset, &remote_stages)
        .expect("plain preset builds no table even under a controller");
    assert_eq!(
        remote.hosted_policy(&flags, &remote_stages).err(),
        Some(SpecError::DeniedHeader {
            path: "view.priority.header".to_owned(),
            name: "x-smg-priority".to_owned(),
        }),
        "controller-backed load-limited spec builds the priority table"
    );
}

#[test]
fn a_gateway_takes_a_shadow_where_its_http_router_serves_single_workers() {
    let text = r#"{"apiVersion":"smg.policy/v1","view":{"labels":["lane=live","lane=trial"]},
                   "profiles":{"p":{"pick":"random"}},
                   "bindings":[{"labels":["lane=live"],"profile":"p",
                                "shadow":{"labels":["lane=trial"]}}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let unlabelled_text = r#"{"apiVersion":"smg.policy/v1",
                              "profiles":{"p":{"pick":"random"}},
                              "bindings":[{"profile":"p","shadow":{"percent":10}}]}"#;
    let unlabelled: PolicySpec = serde_json::from_str(unlabelled_text).expect("a policy spec");
    let refused = SpecError::NotInBuild {
        path: "bindings[0].shadow".to_owned(),
        what: "sending a request's copy to other workers",
    };
    let no_labels = SpecError::NotInBuild {
        path: "bindings[0].shadow".to_owned(),
        what: "a `shadow` with no `labels`",
    };
    let pairs = || RoutingMode::PrefillDecode {
        prefill_urls: Vec::new(),
        decode_urls: Vec::new(),
        prefill_policy: None,
        decode_policy: None,
    };
    let (http, grpc) = (ConnectionMode::Http, ConnectionMode::Grpc);
    for (mode, connection, igw, address, takes) in [
        (None, http, false, false, true),
        (None, http, false, true, true),
        (None, grpc, false, false, false),
        (None, grpc, false, true, false),
        (None, grpc, true, false, true),
        (None, grpc, true, true, true),
        (Some(pairs()), http, false, false, false),
        (Some(pairs()), http, true, false, true),
    ] {
        let mut config = gateway(false, false);
        let case = format!("{mode:?} {connection:?} {igw} {address}");
        config.mode = mode.unwrap_or(config.mode);
        config.connection_mode = connection;
        config.enable_igw = igw;
        config.grand_central_address = address.then(|| "http://127.0.0.1:50051".to_owned());
        // Whatever a host's own catalog says.
        for own in [None, Some(StageRegistry::builtin().sending_copies())] {
            let stages = config.stage_table(own);
            let hosted = config.hosted_policy(&document, &stages);
            let expected = (!takes).then_some(&refused);
            assert_eq!(hosted.err().as_ref(), expected, "{case}");
            let hosted_unlabelled = config.hosted_policy(&unlabelled, &stages);
            let expected_unlabelled = if !takes {
                Some(&refused)
            } else if address {
                Some(&no_labels)
            } else {
                None
            };
            assert_eq!(
                hosted_unlabelled.err().as_ref(),
                expected_unlabelled,
                "unlabelled {case}"
            );
        }
    }
}

#[test]
fn a_gateway_under_a_controller_takes_peer_reads_from_no_catalog() {
    let text = r#"{"apiVersion":"smg.policy/v1","index":{"*":{"peer_reads":{}}},
                   "profiles":{"p":{"pick":"random"}}}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let mut config = gateway(false, false);
    for (address, takes) in [(None, true), (Some("http://127.0.0.1:50051"), false)] {
        config.grand_central_address = address.map(str::to_owned);
        let own = StageRegistry::builtin().naming_peers();
        let hosted = config.hosted_policy(&document, &config.stage_table(Some(own)));
        assert_eq!(hosted.is_ok(), takes, "{address:?}");
    }
}
