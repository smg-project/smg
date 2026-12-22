use super::*;

fn left(settings: &RoutingSettings) -> Vec<LeftOut> {
    let document = settings.policy_document().expect("the settings' document");
    settings.left_out(&document).expect("the planner's answer")
}

fn read(record: &LeftOut) -> (&[PlanName], Option<&str>) {
    let named = match &record.refusal {
        Some(RoutingSettingsError::UnsupportedSetting { setting, .. }) => Some(*setting),
        Some(RoutingSettingsError::Document(SpecError::BadField { path, .. })) => {
            Some(path.as_str())
        }
        Some(other) => panic!("a refusal of another kind: {other}"),
        None => None,
    };
    (&record.plans, named)
}

fn unsaid() -> PolicySettings {
    let mut unsaid = at_flag_defaults("cache_aware");
    if let PolicySettings::CacheAware {
        selection_policy, ..
    } = &mut unsaid
    {
        *selection_policy = Some("another".to_string());
    }
    unsaid
}

fn ring_of(tokens: usize) -> PolicySettings {
    let mut ring = at_flag_defaults("prefix_hash");
    if let PolicySettings::PrefixHash {
        prefix_token_count, ..
    } = &mut ring
    {
        *prefix_token_count = tokens;
    }
    ring
}

fn uncarried() -> PolicySettings {
    ring_of(65_552)
}

const RING: &str = "profiles.prefix_hash.score[0].consistent-hash.prefix_tokens";

#[test]
fn stock_settings_leave_no_family_out() {
    let encode_mode = ModeSettings::EncodePrefillDecode {
        encode_policy: None,
        prefill_policy: None,
        decode_policy: None,
    };
    let mut said = 0;
    for name in PRESETS {
        for mode in [
            ModeSettings::Regular,
            pair_mode(None, None),
            encode_mode.clone(),
        ] {
            for connection_mode in [
                ConnectionModeSetting::Http,
                ConnectionModeSetting::Grpc,
                ConnectionModeSetting::Zmq,
            ] {
                let one_router = RoutingSettings {
                    mode: mode.clone(),
                    connection_mode,
                    ..config(at_flag_defaults(name))
                };
                for settings in [many_routers(one_router.clone()), one_router] {
                    let many = settings.enable_igw;
                    let row = format!("{name}, {mode:?}, {connection_mode:?}, many {many}");
                    let document = settings.policy_document();
                    let document = document.unwrap_or_else(|refusal| panic!("{row}: {refusal}"));
                    assert_eq!(settings.left_out(&document), Ok(Vec::new()), "{row}");
                    said += 1;
                }
            }
        }
    }
    assert_eq!(said, 180, "documents were said");
}

#[test]
fn a_plan_passed_over_leaves_its_family_out_with_its_refusal() {
    let keyed = RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::ConsistentHashing),
            Some(PolicySettings::ConsistentHashing),
        ),
        ..config(unsaid())
    };
    assert_eq!(keyed.policy_document(), pair_alone(&keyed));
    let records = left(&keyed);
    let single: &[PlanName] = &[PlanName::Single];
    assert_eq!(
        records.iter().map(read).collect::<Vec<_>>(),
        [(single, Some("selection_policy"))]
    );
    assert!(matches!(
        &records[0].refusal,
        Some(RoutingSettingsError::UnsupportedSetting { value, .. }) if value == "another"
    ));
}

#[test]
fn many_routers_say_once_the_refusal_two_plans_share() {
    let hashed = |main: PolicySettings| {
        many_routers(RoutingSettings {
            mode: pair_mode(
                Some(PolicySettings::ConsistentHashing),
                Some(PolicySettings::ConsistentHashing),
            ),
            ..config(main)
        })
    };
    let read_all = |settings: &RoutingSettings| -> Vec<(Vec<PlanName>, Option<String>)> {
        let records = left(settings);
        let rows = records.iter().map(read);
        rows.map(|(plans, named)| (plans.to_vec(), named.map(str::to_owned)))
            .collect()
    };
    let record = |plans: &[PlanName], named: &str| (plans.to_vec(), Some(named.to_owned()));
    let both = [PlanName::Epd, PlanName::Single];

    let keyed = hashed(unsaid());
    assert_eq!(keyed.policy_document(), pair_alone(&keyed));
    assert_eq!(read_all(&keyed), [record(&both, "selection_policy")]);

    let mut kept = hashed(uncarried());
    kept.routing_key_override.enabled = true;
    assert_eq!(kept.policy_document(), pair_alone(&kept));
    assert_eq!(read_all(&kept), [record(&both, RING)]);

    // With the override off the plan of two families is not checked and
    // stands: the single family is bound, and the encode family is not.
    let unchecked = many_routers(round_robin_pairs_under(uncarried()));
    assert_eq!(read_all(&unchecked), [record(&[PlanName::Epd], RING)]);

    // The check names the first profile it refuses, and the pair of a regular configuration runs
    // the main ring on both sides.
    let mut regular = many_routers(config(uncarried()));
    regular.routing_key_override.enabled = true;
    let own = regular.policy_document().expect("the regular document");
    assert_eq!(own.bindings.len(), 1);
    let decode_ring = RING.replace("prefix_hash", "decode");
    let pairs = [PlanName::Epd, PlanName::PdPair];
    assert_eq!(read_all(&regular), [record(&pairs, &decode_ring)]);
}

#[test]
fn a_short_ring_beside_cache_aware_leaves_single_requests_out() {
    let settings = many_routers(RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: None,
            prefill_policy: Some(ring_of(8)),
            decode_policy: Some(ring_of(8)),
        },
        ..config(at_flag_defaults("cache_aware"))
    });
    let document = settings.policy_document().expect("the mode's document");
    assert_eq!(document.view.block_size, Some(8));
    assert_eq!(validated(&document).err(), None);
    let records = left(&settings);
    let single: &[PlanName] = &[PlanName::Single];
    let decode_ring = RING.replace("prefix_hash", "decode");
    assert_eq!(
        records.iter().map(read).collect::<Vec<_>>(),
        [(single, Some(decode_ring.as_str()))]
    );
}

#[test]
fn a_family_stands_under_the_last_plan_passed_over_that_binds_it() {
    let refused = |setting: &'static str| unsupported(setting, true, "no document says it");
    let pairs = PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
    let tried = |sides: &'static str, families: &'static str| Tried {
        served: Some([true; 3]),
        passed: vec![
            ([true; 3], refused(sides)),
            ([true, true, false], refused(families)),
        ],
    };
    let record = |plans: &[PlanName], setting: &'static str| LeftOut {
        plans: plans.to_vec(),
        refusal: Some(refused(setting)),
    };
    assert_eq!(
        tried("one", "another").left_out(&pairs),
        [
            record(&[PlanName::Epd], "one"),
            record(&[PlanName::Single], "another")
        ]
    );
    assert_eq!(
        tried("one", "one").left_out(&pairs),
        [record(&[PlanName::Epd, PlanName::Single], "one")]
    );
}

#[test]
fn a_record_reads_as_its_plans_names_then_its_refusal() {
    let refusal = unsupported("one", true, "no document says it");
    let said = refusal.to_string();
    let record = LeftOut {
        plans: vec![PlanName::PdPair, PlanName::Epd],
        refusal: Some(refusal),
    };
    assert_eq!(record.to_string(), format!("pd-pair, epd ({said})"));
    let record = LeftOut {
        plans: vec![PlanName::Single],
        refusal: None,
    };
    assert_eq!(record.to_string(), "single");
}

#[test]
fn a_supplied_document_names_what_it_leaves_out_with_no_refusal() {
    let under = |settings: RoutingSettings, document: &PolicySpec| {
        let supplied = RoutingSettings {
            policy_spec: Some(document.clone()),
            ..settings
        };
        let in_force = supplied.policy_document_in_force(&defaults());
        let in_force = in_force.expect("the supplied document is in force");
        supplied.left_out(&in_force).expect("the planner's answer")
    };
    let no_refusal = |plans: &[PlanName]| {
        vec![LeftOut {
            plans: plans.to_vec(),
            refusal: None,
        }]
    };
    let singles = preset("round_robin");
    let sides = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = sides.expect("the presets of three sides");
    let pairs = PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
    let many = || many_routers(defaults());
    let whole = many().policy_document().expect("the plan of three sides");

    assert_eq!(
        under(many(), &singles),
        no_refusal(&[PlanName::PdPair, PlanName::Epd])
    );
    assert_eq!(under(many(), &sides), no_refusal(&[PlanName::Single]));
    assert_eq!(
        under(many(), &pairs),
        no_refusal(&[PlanName::Single, PlanName::Epd])
    );
    assert_eq!(under(many(), &whole), []);
    let mut bare = singles.clone();
    bare.bindings.clear();
    assert_eq!(
        under(many(), &bare),
        no_refusal(&[PlanName::PdPair, PlanName::Epd])
    );
    assert_eq!(under(defaults(), &singles), []);
    assert_eq!(under(defaults(), &pairs), no_refusal(&[PlanName::Single]));
}

#[test]
fn settings_with_no_document_answer_their_own_refusal() {
    let settings = RoutingSettings {
        dp_minimum_tokens_scheduler: true,
        ..defaults()
    };
    let refused = settings.left_out(&preset("random"));
    assert!(matches!(
        refused,
        Err(RoutingSettingsError::UnsupportedSetting {
            setting: "dp_minimum_tokens_scheduler",
            ..
        })
    ));
    assert_eq!(refused.err(), settings.policy_document().err());
}
