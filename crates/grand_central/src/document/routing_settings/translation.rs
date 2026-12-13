//! The translation of a gateway's routing settings into their policy
//! document: the presets the mode's policies name ([`presets`]) and the
//! configuration's settings written over them ([`written`]), a side at a
//! time, with what the sides of a document and of a binding share.

use std::{cmp::Ordering, collections::BTreeMap, mem, slice};

use serde::Serialize;

use super::{
    unsupported, ConnectionModeSetting, Labelled, LoadMetricSetting, ModeSettings, PolicySettings,
    RoutingSettings, RoutingSettingsError,
};
use crate::{
    document::spec::{
        Admission, AdmissionLoadLimit, Assignment, BindingSpec, BoundedLoadParams, BucketParams,
        ConsistentHashParams, IndexKind, IndexSpec, KeySourceSpec, KvPressureParams,
        LeastLoadParams, OverloadSpec, PolicySpec, PrefixAffinityParams, ProfileNames, ProfileSpec,
        Recovery, RoutingKeySpec, RulePlaced, ScoreSpec, ScoreStage, SessionsSpec, SpecError,
        SpillParams, ViewSpec, WarmupSliceParams, MANUAL_SESSION_HEADER, MAX_HEADERS,
        MAX_KEY_SOURCES,
    },
    engine::view::{threshold_permille, MAX_LOAD_REPORT_AGE_MS},
    policies::{
        bucket,
        cache_aware::{
            Gates, DEFAULT_THRESHOLD, DEFAULT_WARMUP_BLOCKS, DEFAULT_WARMUP_DIVERT_EVERY,
            DEFAULT_WARMUP_SECS, DEFAULT_WARMUP_SHARE, DEFAULT_WARMUP_THIN_RATIO,
        },
        consistent_hashing::target_source,
        manual,
        power_of_two::PowerOfTwoMetric,
    },
    stages::scorers::{
        DEFAULT_KV_PRESSURE_WEIGHT, DEFAULT_MEAN_PREFILL_TOKENS, DEFAULT_THROUGHPUT,
    },
};

impl ModeSettings {
    /// The prefill side's policy: its own, or the main one.
    fn prefill_policy<'a>(&'a self, main: &'a PolicySettings) -> &'a PolicySettings {
        match self {
            Self::PrefillDecode { prefill_policy, .. }
            | Self::EncodePrefillDecode { prefill_policy, .. } => {
                prefill_policy.as_ref().unwrap_or(main)
            }
            Self::Regular | Self::Provider(_) => main,
        }
    }

    /// The decode side's policy: its own, or the main one.
    fn decode_policy<'a>(&'a self, main: &'a PolicySettings) -> &'a PolicySettings {
        match self {
            Self::PrefillDecode { decode_policy, .. }
            | Self::EncodePrefillDecode { decode_policy, .. } => {
                decode_policy.as_ref().unwrap_or(main)
            }
            Self::Regular | Self::Provider(_) => main,
        }
    }

    /// The encode side's policy: its own, or `unnamed`. The main policy is
    /// never the encode side's.
    fn encode_policy<'a>(&'a self, unnamed: &'a PolicySettings) -> &'a PolicySettings {
        match self {
            Self::EncodePrefillDecode { encode_policy, .. } => {
                encode_policy.as_ref().unwrap_or(unnamed)
            }
            Self::Regular | Self::PrefillDecode { .. } | Self::Provider(_) => unnamed,
        }
    }
}

/// The encode side's policy where the configuration names none: encode
/// placement follows an item's content, not the request's main policy.
static ENCODE_DEFAULT: PolicySettings = PolicySettings::ConsistentHashing;

/// The encode side's profile, by its name in a document of three sides.
const ENCODE_SIDE: &str = "encode";

/// A profile of the document and the policy that decides it.
type Side<'a> = (&'static str, &'a PolicySettings);

/// A document and, binding by binding, the sides its plan runs.
pub(super) type Planned<'a> = (PolicySpec, Vec<Vec<Side<'a>>>);

/// The presets the mode's policies name, as a document of one binding, with
/// its profiles: one named for the policy under the regular mode, one a side
/// under the pair and the encode modes. A provider mode of a multi-router
/// gateway reads as the regular mode: the document says the policy of its
/// self-hosted workers.
///
/// A pair mode's document binds two families ([`both_families`]), and the
/// encode mode's does in a gateway of many routers. A gateway of many
/// routers plans its three sides ahead of both ([`three_sided`]). The mode's
/// arm here is then reached only where the main policy's single binding has
/// no document, and plans the mode's own family alone.
pub(super) fn presets(config: &RoutingSettings) -> Result<Planned<'_>, RoutingSettingsError> {
    let (mode, main) = (&config.mode, &config.policy);
    let (prefill, decode) = (mode.prefill_policy(main), mode.decode_policy(main));
    let regular = || -> Result<_, RoutingSettingsError> {
        Ok((PolicySpec::preset(main.name())?, vec![(main.name(), main)]))
    };
    let (document, sides) = match mode {
        ModeSettings::Regular => regular()?,
        ModeSettings::PrefillDecode {
            prefill_policy: _,
            decode_policy: _,
        } => (
            PolicySpec::pair_presets(prefill.name(), decode.name())?,
            vec![("prefill", prefill), ("decode", decode)],
        ),
        ModeSettings::EncodePrefillDecode {
            encode_policy: _,
            prefill_policy: _,
            decode_policy: _,
        } => {
            let encode = mode.encode_policy(&ENCODE_DEFAULT);
            (
                PolicySpec::epd_presets(encode.name(), prefill.name(), decode.name())?,
                vec![
                    (ENCODE_SIDE, encode),
                    ("prefill", prefill),
                    ("decode", decode),
                ],
            )
        }
        ModeSettings::Provider(_) => match config.provider_alone() {
            Some(provider) => return Err(provider_mode(provider)),
            None => regular()?,
        },
    };
    Ok((document, vec![sides]))
}

/// The document that binds pairs and single requests side by side: the pair
/// binding first, which a single request passes over, and the single
/// binding behind it for every other request. Two configurations say it. A gateway
/// of many routers serves pairs and single workers. A gateway in the pair
/// mode, of many routers or of one, places one single request beside its
/// pairs over HTTP: a token count takes one prefill worker, and the
/// gateway's own routing places it by the main policy. Each family runs
/// under the policies the gateway's own routing gives it. The sides of a
/// pair run under the mode's side policies, which are the main policy in a
/// regular configuration. Single requests run under the main policy.
///
/// Over gRPC or ZMQ the pair mode counts tokens with no worker, as the
/// encode mode does. A gateway of one router then places no single request
/// and its document plans the pair alone: a binding no request reaches
/// would still add the main policy's needs to the document's. A gateway of
/// many routers serves single workers however it reaches them, in the
/// encode mode too: there the first binding is the mode's own, with its
/// three sides.
///
/// `None` where the document plans one family: a regular configuration of
/// one router, the encode mode of one router, and a pair mode of one router
/// over gRPC or ZMQ. A gateway of one router in the encode mode counts
/// tokens with no worker, so its document binds no single request.
///
/// The manual policy is planned as every other is. On both sides of a pair
/// it runs under the binding's one rule, in a regular configuration of many
/// routers too, where each side takes the main policy.
///
/// A gateway of many routers outside the encode mode plans its three sides
/// ahead of this plan ([`three_sided`]), and this one stands where that
/// plan has no document.
pub(super) fn both_families(
    config: &RoutingSettings,
) -> Result<Option<Planned<'_>>, RoutingSettingsError> {
    let (mode, main) = (&config.mode, &config.policy);
    let (both, encode) = match mode {
        ModeSettings::Regular | ModeSettings::Provider(_) => (config.enable_igw, None),
        ModeSettings::PrefillDecode {
            prefill_policy: _,
            decode_policy: _,
        } => (
            config.enable_igw || config.connection_mode == ConnectionModeSetting::Http,
            None,
        ),
        ModeSettings::EncodePrefillDecode {
            encode_policy: _,
            prefill_policy: _,
            decode_policy: _,
        } => (config.enable_igw, Some(mode.encode_policy(&ENCODE_DEFAULT))),
    };
    if !both {
        return Ok(None);
    }
    families(mode, main, encode).map(Some)
}

/// The document of a gateway of many routers outside the encode mode, with
/// an encode side: the three sides under one binding, and the single
/// binding behind it. Such a gateway mounts the
/// three-sided router in every mode, and a model with an encode pool goes
/// to it. Its encode side runs under the encode side's default policy, and
/// its pair's two sides under the mode's side policies, as the pair plan's
/// do ([`both_families`]): the pair's two profiles are that plan's.
///
/// `None` for a gateway of one router, which mounts that router under the
/// encode mode alone, and for the encode mode, whose plan of two families
/// is this one already. A setting with no document under three sides
/// leaves the plan where it is written.
///
/// The manual policy on both sides of the pair is planned. Its rule places
/// the pair's two sides, each by its own session, and the encode side
/// places an item by its own policy. A regular configuration under the
/// manual policy is such a pair: each side takes the main policy, as the
/// gateway's own routing gives it to a side that names none. On one side
/// of the two the policy is planned too: its rule names that side and
/// covers it alone.
///
/// The plan reads three of the settings and takes them as they are: the
/// mode, the main policy, and whether the gateway is one of many routers.
pub(super) fn three_sided<'a>(
    mode: &'a ModeSettings,
    main: &'a PolicySettings,
    many_routers: bool,
) -> Result<Option<Planned<'a>>, RoutingSettingsError> {
    let encode_mode = matches!(mode, ModeSettings::EncodePrefillDecode { .. });
    if !many_routers || encode_mode {
        return Ok(None);
    }
    families(mode, main, Some(&ENCODE_DEFAULT)).map(Some)
}

/// The plan of two families: the pair's sides under one binding, with
/// `encode` as a third side ahead of them where one is named, and the main
/// policy's single binding behind it. A single request passes over the
/// first binding, whose plan has no side for it. The sides' policies are
/// the mode's own, or `main` where the mode names none.
fn families<'a>(
    mode: &'a ModeSettings,
    main: &'a PolicySettings,
    encode: Option<&'a PolicySettings>,
) -> Result<Planned<'a>, RoutingSettingsError> {
    let (prefill, decode) = (mode.prefill_policy(main), mode.decode_policy(main));
    let mut sides = vec![("prefill", prefill), ("decode", decode)];
    let mut document = match encode {
        Some(encode) => {
            sides.insert(0, (ENCODE_SIDE, encode));
            PolicySpec::epd_presets(encode.name(), prefill.name(), decode.name())?
        }
        None => PolicySpec::pair_presets(prefill.name(), decode.name())?,
    };
    let single = PolicySpec::preset(main.name())?;
    document.profiles.extend(single.profiles);
    document.sessions.extend(single.sessions);
    document.bindings.extend(single.bindings);
    Ok((document, vec![sides, vec![(main.name(), main)]]))
}

/// Whether `document` was written from `plan`. The settings try their plans
/// in turn and write the first that stands. A plan of two families binds two
/// bindings and the mode's own plan one, and the two plans of two families
/// lead with two plans' names: the count of bindings and the first one's
/// plan say which plan a document came from.
pub(super) fn written_from((planned, bindings): &Planned<'_>, document: &PolicySpec) -> bool {
    let leads = |spec: &PolicySpec| spec.bindings.first().map(|binding| binding.plan);
    bindings.len() == document.bindings.len() && leads(planned) == leads(document)
}

/// Writes the configuration's settings over a planned document: each side's
/// policy into its profile, what the sides of a binding share into that
/// binding, and what every side shares into the places the document holds
/// once. The shed word lands on every binding, and the overload thresholds
/// as load limits of each binding's roles. `lends_rings` is the
/// host's word that it lends its ring to every request a ring places
/// ([`StageRegistry::lending_rings`](crate::stages::StageRegistry::lending_rings)).
pub(super) fn written<'a>(
    config: &'a RoutingSettings,
    planned: Planned<'a>,
    lends_rings: bool,
) -> Result<PolicySpec, RoutingSettingsError> {
    written_with(config, planned, &[], lends_rings)
}

/// A label's refusal, from the builder's own for its side or its binding: a
/// setting the document has no place for under the label's policy. A
/// parting of the presets and this module is no label's, and passes as it
/// is: a host leaves a refused label out and calls again, which would
/// leave the parting unsaid.
pub(super) fn label_refused(
    model: &str,
    policy: &PolicySettings,
    refusal: RoutingSettingsError,
) -> RoutingSettingsError {
    match refusal {
        RoutingSettingsError::UnsupportedSetting { .. }
        | RoutingSettingsError::Disagreement { .. } => RoutingSettingsError::Label {
            model: model.to_owned(),
            policy: policy.name().to_owned(),
            reason: refusal.to_string(),
        },
        // Each kind is named: a new one builds once its answer is written.
        RoutingSettingsError::NoStage { .. }
        | RoutingSettingsError::NoPart { .. }
        | RoutingSettingsError::Document(_)
        | RoutingSettingsError::Label { .. } => refusal,
    }
}

/// One label's side of the document, written as a side of the settings is.
/// Its policy's preset is its profile. The policy's settings are written
/// into that profile and into the places the document's sides share, with
/// what its one binding holds. The profile stands under the label's own
/// name ([`RoutingSettings::label_profile`]). So each labelled model has a
/// profile of its own, and no two models run one stage.
///
/// The spec holds a bounded count of profiles. Its own check holds that
/// bound for the whole spec and names no model. So a label whose profile
/// would pass the bound is refused here, in that check's words, and costs
/// no other model its spec.
///
/// The index its policy names is answered beside the side and shared with
/// no other. The document's index is a map by model, so a label's stands
/// under its own model's id. The settings' sides keep the one they share.
fn label_side<'a>(
    model: &str,
    policy: &'a PolicySettings,
    config: &RoutingSettings,
    document: &mut PolicySpec,
    shared: &mut Shared<'a>,
) -> Result<(Bound, Option<IndexNumbers>), RoutingSettingsError> {
    let name = policy.name();
    let count = document.profiles.len() + 1;
    if count > usize::from(u16::MAX) {
        let bound = SpecError::TooManyProfiles {
            count,
            max: u16::MAX,
        };
        return Err(RoutingSettingsError::Label {
            model: model.to_owned(),
            policy: name.to_owned(),
            reason: bound.to_string(),
        });
    }
    let preset = PolicySpec::preset(name)?.profiles.remove(name);
    let preset = preset.ok_or(RoutingSettingsError::NoPart {
        policy: name,
        part: "profile",
    })?;
    let own_name = RoutingSettings::label_profile(name, model);
    let profile = document.profiles.entry(own_name).or_insert(preset);
    let of_settings = shared.index.take();
    let written = write_policy(policy, config, profile, shared);
    let own = mem::replace(&mut shared.index, of_settings);
    written?;
    if matches!(policy, PolicySettings::Manual { .. }) {
        shared.bound.manual_sides.push("single");
    }
    if let Some(sources) = key_sources(policy, config)? {
        shared.bound.keys.push((name, sources));
    }
    if override_places(policy, config) {
        shared.bound.overridden.push("single");
    }
    Ok((mem::take(&mut shared.bound), own))
}

/// The binding of one label's model: its policy's preset binding, for that
/// model alone and its own profile ([`RoutingSettings::label_profile`]).
/// What its side holds is written into it as a plan of one side. The
/// headers its side lists in the view join the view's list behind the ones
/// that stand there, each once.
///
/// The list holds a bounded count, which the document's own check holds
/// for every model at once. A label whose headers would pass it is refused
/// here, in that check's words, so it costs no other model its document.
///
/// Its sticky rule, where its side writes one, stands among `rules`, the
/// document's own, under the name its binding says ([`named_rule`]).
fn label_binding(
    model: &str,
    policy: &PolicySettings,
    side: Bound,
    config: &RoutingSettings,
    view_headers: &mut Vec<String>,
    key: &OneKey,
    rules: &mut BTreeMap<String, SessionsSpec>,
) -> Result<BindingSpec, RoutingSettingsError> {
    let name = policy.name();
    let mut binding =
        PolicySpec::preset(name)?
            .bindings
            .pop()
            .ok_or(RoutingSettingsError::NoPart {
                policy: name,
                part: "binding",
            })?;
    model.clone_into(&mut binding.matcher.model);
    let named = RoutingSettings::label_profile(name, model);
    binding.profile = Some(ProfileNames::One(named));
    // The preset's own rule stayed with the preset's document: the side
    // writes this binding's below.
    binding.sessions = None;
    // A side lists each of its headers once. The ones the view holds stay
    // where they stand, and a list the settings' own sides took past the
    // bound is theirs: a label that adds no header is not refused for it.
    let mut headers = Vec::new();
    side.write(config, 1, &mut binding, &mut headers, key, rules)?;
    headers.retain(|header| !view_headers.contains(header));
    let count = view_headers.len() + headers.len();
    if !headers.is_empty() && count > MAX_HEADERS {
        let bound = SpecError::TooManyHeaders {
            count,
            max: MAX_HEADERS,
        };
        return Err(RoutingSettingsError::Label {
            model: model.to_owned(),
            policy: policy.name().to_owned(),
            reason: bound.to_string(),
        });
    }
    view_headers.extend(headers);
    Ok(binding)
}

/// [`written`] with the labels' sides. Each label is one more side of one,
/// written by its policy as the main policy's side is. It is bound for its
/// model alone, right ahead of the binding of every model's single
/// requests. A plan with no such binding binds no label.
///
/// The settings' own sides are written first. A label adds to the view's
/// headers and writes its model's own entry of the index. Its keyed side
/// must agree with the settings' other keyed sides ([`KeyLists`]). Where
/// the label asks the view for their list, the manual policy's rules
/// read their headers from the view's block, and a binding whose sides
/// name no source stands in no such spec. A label's ring keeps its
/// depths under every gateway: no document of a label's stood before it.
/// A label of the main policy is the exception: it writes the settings'
/// own side again, and keeps what that side keeps.
///
/// A host that lends its ring (`lends_rings`) holds no ring to a block
/// size, a label's neither. Its ring keys a prompt by its heads, cut in
/// tokens, and reads no block: a key ends where the gateway's own policy
/// ends it, beside any size another policy names. So no ring's depths are
/// asked ([`rings_keep_their_depths`]), and both families are bound.
pub(super) fn written_with<'a>(
    config: &'a RoutingSettings,
    (mut document, bindings): Planned<'a>,
    labels: &'a [Labelled<'a>],
    lends_rings: bool,
) -> Result<PolicySpec, RoutingSettingsError> {
    // A plan of several sides runs the pair: the pairing mode is its rule.
    if bindings.iter().any(|sides| sides.len() > 1) {
        document.plans.pd_pair.pairing = config.pd_pairing_mode;
    }
    let mut shared = Shared::default();
    let mut bound = Vec::with_capacity(bindings.len());
    for sides in &bindings {
        for &(side, policy) in sides {
            let profile =
                document
                    .profiles
                    .get_mut(side)
                    .ok_or_else(|| RoutingSettingsError::NoPart {
                        policy: policy.name(),
                        part: "profile",
                    })?;
            // The encode side places an item by its own policy: it reads no
            // key of the request's, the override never places it and no
            // session rule does. So the manual policy is no encode side's, as
            // the gateway's own check holds: `validate_encode_policy`
            // (`model_gateway/src/config/validation.rs`).
            if side == ENCODE_SIDE {
                if matches!(policy, PolicySettings::Manual { .. }) {
                    return Err(unsupported(
                        "encode_policy",
                        policy.name(),
                        "a session rule places no item: an item goes to its encoder by its side's policy",
                    ));
                }
                shared.bound.encode_side = true;
            }
            write_policy(policy, config, profile, &mut shared)?;
            if side != ENCODE_SIDE {
                if matches!(policy, PolicySettings::Manual { .. }) {
                    shared.bound.manual_sides.push(side);
                }
                if let Some(sources) = key_sources(policy, config)? {
                    shared.bound.keys.push((policy.name(), sources));
                }
                if override_places(policy, config) {
                    shared.bound.overridden.push(side);
                }
            }
        }
        bound.push((sides.len(), mem::take(&mut shared.bound)));
    }
    // A ring whose depth holds no block of the default size has no key in
    // that size. Where no policy of the document names a size, the
    // settings name the one such rings count in, ahead of every label: a
    // label that names another size is refused by its name, as a second
    // size is.
    if shared.block_size.is_none() {
        shared.block_size = size_of_short_rings(&shared, &document.view, &bound);
    }
    // A pair mode of one router binds its single request for one side
    // route, a token count: that binding leaves the pairs' keys where they
    // were. Many routers serve each family as a fleet of its own, and keep
    // the document's one size for both, as they did. The encode mode of
    // many routers had its own document alone: its rings keep their depths
    // too, so the single binding costs it no document that was taken. The
    // sticky override changes none of this: its rule reads no block, so
    // the plan of three sides keeps under it the size it has without it,
    // and so does the plan of two families where that one stands. A host
    // that lends its ring is asked nothing: no key of its rings ends on a
    // block.
    let encode_mode = matches!(config.mode, ModeSettings::EncodePrefillDecode { .. });
    if !lends_rings && (!config.enable_igw || encode_mode) {
        rings_keep_their_depths(&shared, &document.view, &bound)?;
    }
    // The binding of every model's single requests: the last plan of one
    // side. A label's side shares the document's one view with the sides
    // above, and a label's ring keeps its depths beside the size they
    // name, in a gateway of many routers too: a label's ring is a new one.
    // A label of the main policy is the exception, below. A label names
    // the size a silent ring counts in, so it moves no ring of theirs and
    // none of a label before it: its own side is the one to read.
    let single = bindings.iter().rposition(|sides| sides.len() == 1);
    let mut sides_of_labels = Vec::with_capacity(labels.len());
    let mut indexes_of_labels = Vec::with_capacity(labels.len());
    // The spec names its key's sources once, for the sides of every
    // binding: the settings' own first, then each label's side behind
    // them, each side read once. A label whose policy reads another list
    // is that label's refusal.
    let mut keys = KeyLists::default();
    keys.read(bound.iter_mut().map(|(_, bound)| bound), config)?;
    if single.is_some() {
        for (model, policy) in labels {
            let refused = |refusal: RoutingSettingsError| label_refused(model, policy, refusal);
            let (mut side, index) =
                label_side(model, policy, config, &mut document, &mut shared).map_err(refused)?;
            keys.read([&mut side], config).map_err(refused)?;
            let side = (1, side);
            // A label of the main policy writes the settings' own side
            // again: what the settings' sides keep, it keeps. A host that
            // lends its ring holds a label's ring to no size either.
            if !lends_rings && policy.name() != config.policy.name() {
                rings_keep_their_depths(&shared, &document.view, slice::from_ref(&side))
                    .map_err(refused)?;
            }
            sides_of_labels.push(side);
            indexes_of_labels.push((*model, index));
        }
    }
    shared.write(&mut document)?;
    // A label's index stands under its model's own id. It is written only
    // where it says another thing than the document answers for that model
    // without it. That answer is the settings' one entry, or the defaults
    // where they wrote none.
    for (model, index) in indexes_of_labels {
        let Some(index) = index.map(index_spec) else {
            continue;
        };
        let answered = document.index_for(model).map(|(_, held)| held.clone());
        if answered.unwrap_or_default() != index {
            document.index.insert(model.to_owned(), index);
        }
    }
    if document.bindings.is_empty() || document.bindings.len() != bound.len() {
        return Err(RoutingSettingsError::NoPart {
            policy: config.policy.name(),
            part: "binding",
        });
    }
    let key = keys.one_key();
    // Each binding's sticky rule is written from the settings below, under
    // a name of this document's own: the presets' own rules leave first.
    document.sessions.clear();
    for binding in &mut document.bindings {
        binding.sessions = None;
    }
    for (binding, (sides, bound)) in document.bindings.iter_mut().zip(bound) {
        let (headers, rules) = (&mut document.view.headers, &mut document.sessions);
        bound.write(config, sides, binding, headers, &key, rules)?;
    }
    if let Some(single) = single {
        for (at, ((model, policy), (_, side))) in labels.iter().zip(sides_of_labels).enumerate() {
            let (headers, rules) = (&mut document.view.headers, &mut document.sessions);
            let binding = label_binding(model, policy, side, config, headers, &key, rules)
                .map_err(|refusal| label_refused(model, policy, refusal))?;
            document.bindings.insert(single + at, binding);
        }
    }
    // The view's block is the spec's one list, over whatever the presets
    // wrote: none where no side reads a key, and none where the manual
    // policy's rules name the headers themselves.
    document.view.routing_key = key.list.filter(|_| key.in_view);
    let shed = OverloadSpec {
        shed_when_all_vetoed: config.worker_overload_shed,
        ..OverloadSpec::default()
    };
    let shed = unless(shed, OverloadSpec::default());
    for binding in &mut document.bindings {
        binding.overload.clone_from(&shed);
    }
    if config.worker_overload_protection {
        let thresholds = (
            config.worker_overload_waiting_requests,
            config.worker_overload_token_usage,
        );
        write_overload_limits(thresholds, config.load_monitor_interval_ms, &mut document);
    }
    Ok(document)
}

/// The block size the settings name for the view where no policy of the
/// document names one and a prefix ring's depth holds no block of the
/// default size. A policy the document does not write names none for it.
/// Such a ring has no key in that size: its key ends with the last whole
/// block at or under its depth, so the document's own check refuses its
/// stage ([`ViewSpec::compare_depth`]). The gateway's own policy keys a
/// prompt by that many tokens all the same. The settings then name the
/// largest size that every ring's depth and every cache boundary of the
/// document ends on a whole block of, their greatest common divisor: each
/// key ends at its whole depth. They name it only where the check takes
/// each of those depths in it, so a request carries no more blocks than
/// the view's bound, whatever the size. Otherwise they name none, and none
/// where every ring holds a block of the default size: the document stands
/// as it stood, and the check answers for it as it did.
fn size_of_short_rings(
    shared: &Shared<'_>,
    view: &ViewSpec,
    bound: &[(usize, Bound)],
) -> Option<usize> {
    let silent = Gates::default().block_size;
    let rings = || {
        let sides = bound.iter();
        sides.flat_map(|(_, binding)| binding.rings.iter().copied())
    };
    if rings().all(|depth| view.compare_depth(depth, silent) != Ordering::Less) {
        return None;
    }
    let boundaries = shared.boundaries.unwrap_or_default();
    let boundaries = boundaries.iter().map(|&at| u32::try_from(at).ok());
    let depths: Vec<u32> = rings().map(Some).chain(boundaries).collect::<Option<_>>()?;
    let size = depths.iter().copied().fold(0, common_divisor);
    let held = |&depth: &u32| view.compare_depth(depth, size) == Ordering::Equal;
    let size = depths.iter().all(held).then_some(size)?;
    usize::try_from(size).ok()
}

/// The greatest common divisor of two counts: the other one where one of
/// them is zero.
fn common_divisor(left: u32, right: u32) -> u32 {
    match left.checked_rem(right) {
        Some(rest) => common_divisor(right, rest),
        None => left,
    }
}

/// A prefix ring keeps the depths its key ends at, in a gateway of one
/// router and in the encode mode of many routers. The view holds one block
/// size for every profile. A ring names none: its key ends with the last
/// whole block at or under its depth, counted in the view's size, and at
/// each of the view's boundaries the same way. Where another binding's
/// policy names a size, the ring counts in it if each of those depths ends
/// on a whole block of that size, one the view carries, as the document's
/// own check reads it ([`ViewSpec::compare_depth`]): the key of a prompt
/// that reaches a depth then ends at that depth. The refusal says the two
/// ways a size fails. A depth or a boundary ends on no whole block of it:
/// the key would end at another token, or hold no block. Or a depth is
/// more blocks of it than a request carries, which the controller's check
/// refuses. Such settings are an unsupported setting of the other family,
/// and the document plans the mode's own family alone.
/// Sides of one binding that name a size beside a ring say one document
/// together, as they did.
///
/// The rule is a ring's that counts in blocks. A host that lends its ring
/// is not asked ([`written_with`]): its ring reads none.
fn rings_keep_their_depths(
    shared: &Shared<'_>,
    view: &ViewSpec,
    bound: &[(usize, Bound)],
) -> Result<(), RoutingSettingsError> {
    let Some(named) = shared.block_size else {
        return Ok(());
    };
    let silent = usize::try_from(Gates::default().block_size).unwrap_or(usize::MAX);
    let own = |binding: &Bound| binding.block_size.unwrap_or(silent);
    let ends_whole = |depth: u32| {
        u32::try_from(named).is_ok_and(|named| {
            depth.checked_rem(named) == Some(0)
                && view.compare_depth(depth, named) == Ordering::Equal
        })
    };
    // The depths the document's own check holds a ring to: the ring's own
    // and each of the view's boundaries.
    let boundaries = shared.boundaries.unwrap_or_default();
    let counts_in = |binding: &Bound| {
        let rings = binding.rings.iter().map(|&depth| Some(depth));
        let boundaries = boundaries.iter().map(|&at| u32::try_from(at).ok());
        rings
            .chain(boundaries)
            .all(|depth| depth.is_some_and(ends_whole))
    };
    match bound.iter().find(|(_, binding)| {
        !binding.rings.is_empty() && own(binding) != named && !counts_in(binding)
    }) {
        Some((_, binding)) => Err(unsupported(
            "block_size",
            format!("{} and {named}", own(binding)),
            "a prefix ring counts its key in the document's one block size, and its depth or a cache boundary ends on no whole block of the size another binding's policy names, or holds more of those blocks than a request carries",
        )),
        None => Ok(()),
    }
}

fn provider_mode(mode: &'static str) -> RoutingSettingsError {
    unsupported(
        "mode",
        mode,
        "a provider mode places its requests by no routing policy",
    )
}

/// Writes one side's policy over its preset: its settings into the stages of
/// its profile, and into the places the document's sides share.
fn write_policy<'a>(
    policy: &'a PolicySettings,
    config: &RoutingSettings,
    profile: &mut ProfileSpec,
    shared: &mut Shared<'a>,
) -> Result<(), RoutingSettingsError> {
    let name = policy.name();
    match policy {
        PolicySettings::Random
        | PolicySettings::RoundRobin
        | PolicySettings::Passthrough
        | PolicySettings::ConsistentHashing => Ok(()),
        PolicySettings::PowerOfTwo { load_metric } => {
            let metric = match *load_metric {
                LoadMetricSetting::ExpectedWait => PowerOfTwoMetric::ExpectedWait,
                LoadMetricSetting::Requests => PowerOfTwoMetric::Requests,
                LoadMetricSetting::LeastRequests => PowerOfTwoMetric::LeastRequests,
                LoadMetricSetting::ResidentTokens { request_tokens } => {
                    PowerOfTwoMetric::ResidentTokens {
                        request_tokens: narrow("load_metric.request_tokens", request_tokens)?,
                    }
                }
            };
            // The preset in its metric's form: the form's scorers and picker
            // under the side's own filters.
            let form = PolicySpec::power_of_two(metric)?
                .profiles
                .remove(name)
                .ok_or(RoutingSettingsError::NoPart {
                    policy: name,
                    part: "profile",
                })?;
            (profile.score, profile.pick) = (form.score, form.pick);
            Ok(())
        }
        PolicySettings::LeastLoad {
            kv_pressure_weight,
            mean_prefill_tokens,
            default_throughput,
        } => {
            let written = LeastLoadParams {
                kv_pressure_weight: unless(*kv_pressure_weight as f32, DEFAULT_KV_PRESSURE_WEIGHT),
                mean_prefill_tokens: unless(*mean_prefill_tokens, DEFAULT_MEAN_PREFILL_TOKENS),
                default_throughput: unless(*default_throughput as f32, DEFAULT_THROUGHPUT),
                ..LeastLoadParams::default()
            };
            if written != LeastLoadParams::default() {
                restage(profile, name, "least-load", written.weight, |weight| {
                    ScoreStage::LeastLoad(LeastLoadParams { weight, ..written })
                })?;
            }
            Ok(())
        }
        PolicySettings::Bucket {
            balance_abs_threshold,
            balance_rel_threshold,
            bucket_adjust_interval_secs,
        } => {
            let written = BucketParams {
                abs_threshold: unless(
                    threshold(*balance_abs_threshold),
                    bucket::DEFAULT_ABS_THRESHOLD,
                ),
                rel_threshold: unless(*balance_rel_threshold, bucket::DEFAULT_REL_THRESHOLD),
                adjust_interval_s: unless(
                    narrow("bucket_adjust_interval_secs", *bucket_adjust_interval_secs)?,
                    bucket::DEFAULT_ADJUST_INTERVAL_S,
                ),
                ..BucketParams::default()
            };
            if written != BucketParams::default() {
                restage(profile, name, "bucket", written.weight, |weight| {
                    ScoreStage::Bucket(BucketParams { weight, ..written })
                })?;
            }
            Ok(())
        }
        PolicySettings::Manual {
            eviction_interval_secs,
            max_idle_secs,
            assignment_mode,
        } => {
            // The manual preset places by the binding's session rule: its
            // settings land there, one set for the sides that run it. The
            // caller lists the side by its name.
            share(
                &mut shared.bound.manual,
                (*eviction_interval_secs, *max_idle_secs, *assignment_mode),
                "eviction_interval_secs, max_idle_secs, assignment_mode",
            )
        }
        PolicySettings::PrefixHash {
            prefix_token_count,
            load_factor,
            balance_abs_threshold,
            cache_boundaries,
        } => {
            // The preset names the ring's three numbers itself, so they are
            // written whatever they are.
            let depth = narrow("prefix_token_count", *prefix_token_count)?;
            shared.bound.rings.push(depth);
            let prefix_tokens = Some(depth);
            let bounded_load = Some(BoundedLoadParams {
                factor: Some(*load_factor),
                abs_margin: Some(threshold(*balance_abs_threshold)),
            });
            let bare = ConsistentHashParams::default().weight;
            restage(profile, name, "consistent-hash", bare, |weight| {
                ScoreStage::ConsistentHash(ConsistentHashParams {
                    weight,
                    prefix_tokens,
                    bounded_load,
                    ..ConsistentHashParams::default()
                })
            })?;
            share(
                &mut shared.boundaries,
                cache_boundaries.as_slice(),
                "cache_boundaries",
            )
        }
        PolicySettings::CacheAware {
            cache_threshold,
            balance_abs_threshold,
            balance_rel_threshold,
            balance_prefix_margin_tokens,
            balance_uncached_credit,
            eviction_interval_secs,
            max_tree_size,
            block_size,
            balance_token_usage_threshold,
            overload_token_usage_threshold,
            overlap_decay,
            selection_temperature,
            cache_index,
            cache_ttl_secs,
            cache_boundaries,
            selection_policy,
            selection_accounting_ttl_ms,
        } => {
            if let Some(named) = selection_policy.as_deref() {
                return Err(unsupported(
                    "selection_policy",
                    named,
                    "the document names a picker, and no selection policy but the default",
                ));
            }
            // The gates a silent profile runs under, as the controller builds
            // them.
            let gates = Gates::default();
            let spill = SpillParams {
                abs: unless(threshold(*balance_abs_threshold), gates.abs),
                rel: unless(*balance_rel_threshold, gates.rel),
                prefix_margin_tokens: unless(
                    *balance_prefix_margin_tokens,
                    gates.prefix_margin_tokens,
                ),
                uncached_credit: unless(*balance_uncached_credit, false),
            };
            // The classic hash index reads no match threshold: a holder at
            // any boundary is its hit, however small its share of the
            // request. The record of the kind hash states a holder at its
            // boundary, so its stage counts a holder at every share.
            let match_threshold = match cache_index {
                IndexKind::Hash => 0.0,
                IndexKind::Tree => *cache_threshold,
            };
            // The classic hash index reads no overlap decay: among the
            // holders of a request's deepest boundary it picks by the
            // least expected wait, whatever backlog each reports. The
            // stage ranks a prefix's holders by their backlog under a
            // decay, so the settings write none beside that index.
            let decay = match cache_index {
                IndexKind::Hash => 0.0,
                IndexKind::Tree => *overlap_decay,
            };
            let affinity = PrefixAffinityParams {
                threshold: unless(match_threshold, DEFAULT_THRESHOLD),
                decay: unless(decay, 0.0),
                // The classic policy draws under its temperature among the
                // workers that hold the prefix: the stage's own draw.
                temperature: unless(*selection_temperature, 0.0),
                accounting_ttl_ms: unless(*selection_accounting_ttl_ms, 0),
                spill: unless(spill, SpillParams::default()),
                ..PrefixAffinityParams::default()
            };
            if affinity != PrefixAffinityParams::default() {
                restage(
                    profile,
                    name,
                    "prefix-affinity",
                    affinity.weight,
                    |weight| {
                        ScoreStage::PrefixAffinity(PrefixAffinityParams { weight, ..affinity })
                    },
                )?;
            }
            let pressure = KvPressureParams {
                spread: unless(*balance_token_usage_threshold, gates.kv_spread),
                ceiling: unless(*overload_token_usage_threshold, gates.kv_ceiling),
                ..KvPressureParams::default()
            };
            if pressure != KvPressureParams::default() {
                restage(profile, name, "kv-pressure", pressure.weight, |weight| {
                    ScoreStage::KvPressure(KvPressureParams { weight, ..pressure })
                })?;
            }
            // The classic hash index calls no warm-up slice: a worker
            // admitted beside older ones takes no share of the requests,
            // so a turn of a conversation stays with its holder. A window
            // and a thin ratio of zero keep nobody young and nobody thin.
            let (warmup_secs, warmup_thin_ratio) = match cache_index {
                IndexKind::Hash => (0, 0.0),
                IndexKind::Tree => (config.worker_warmup_secs, config.worker_warmup_thin_ratio),
            };
            let warmup = WarmupSliceParams {
                secs: unless(warmup_secs, DEFAULT_WARMUP_SECS),
                share: unless(config.worker_warmup_share, DEFAULT_WARMUP_SHARE),
                blocks: unless(
                    narrow("worker_warmup_blocks", config.worker_warmup_blocks)?,
                    DEFAULT_WARMUP_BLOCKS,
                ),
                thin_ratio: unless(warmup_thin_ratio, DEFAULT_WARMUP_THIN_RATIO),
                divert_every: unless(
                    config.worker_warmup_divert_every,
                    DEFAULT_WARMUP_DIVERT_EVERY,
                ),
                // The slice counts a hit as a miss by the settings' match
                // threshold under an index of either kind: it judges what
                // the cache events hold, which no boundary keys.
                miss_share: unless(*cache_threshold, DEFAULT_THRESHOLD),
                ..WarmupSliceParams::default()
            };
            if warmup != WarmupSliceParams::default() {
                restage(profile, name, "warmup-slice", warmup.weight, |weight| {
                    ScoreStage::WarmupSlice(WarmupSliceParams { weight, ..warmup })
                })?;
            }
            share(&mut shared.block_size, *block_size, "block_size")?;
            shared.bound.block_size = Some(*block_size);
            share(
                &mut shared.boundaries,
                cache_boundaries.as_slice(),
                "cache_boundaries",
            )?;
            share(
                &mut shared.index,
                (
                    *cache_index,
                    narrow("cache_ttl_secs", *cache_ttl_secs)?,
                    narrow("max_tree_size", *max_tree_size)?,
                    narrow("eviction_interval_secs", *eviction_interval_secs)?,
                ),
                "cache_index, cache_ttl_secs, max_tree_size, eviction_interval_secs",
            )
        }
    }
}

/// Puts a stage in the place of the profile's stage of that name, at the
/// weight the preset gives it. A stage the preset names bare weighs what its
/// parameters default to in the controller: the caller hands that as `bare`.
fn restage(
    profile: &mut ProfileSpec,
    policy: &'static str,
    stage: &'static str,
    bare: f32,
    written: impl FnOnce(f32) -> ScoreStage,
) -> Result<(), RoutingSettingsError> {
    let missing = RoutingSettingsError::NoStage { policy, stage };
    let Some(entry) = profile.score.iter_mut().find(|entry| entry.name() == stage) else {
        return Err(missing);
    };
    let weight = match entry {
        ScoreSpec::Name(_) => bare,
        ScoreSpec::Params(preset) => preset.weight(),
        ScoreSpec::Added { .. } => return Err(missing),
    };
    *entry = written(weight).into();
    Ok(())
}

/// `value` where it differs from `silent`, what the document means where
/// it says nothing.
fn unless<T: PartialEq>(value: T, silent: T) -> Option<T> {
    (value != silent).then_some(value)
}

/// A number of the configuration in the document's width.
fn narrow<T, U>(setting: &'static str, value: U) -> Result<T, RoutingSettingsError>
where
    T: TryFrom<U>,
    U: Copy + ToString,
{
    T::try_from(value).map_err(|_| unsupported(setting, value, "past the document's range"))
}

/// A balance threshold in the document's width. One past the width lands as
/// the width's largest number: no load reaches either, so the stage that
/// reads it decides the same under both.
fn threshold(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Seconds of a session rule in the document's width. The rule reads its
/// largest value as for ever, so a setting that large has no place in it.
fn seconds(setting: &'static str, secs: u64) -> Result<u32, RoutingSettingsError> {
    narrow(setting, secs).and_then(|narrowed: u32| {
        unless(narrowed, u32::MAX).ok_or_else(|| {
            unsupported(
                setting,
                secs,
                "the document reads this many seconds as for ever",
            )
        })
    })
}

/// A sticky map's idle time and sweep interval as a session rule's `ttl_s`
/// and `sweep_s`, each with the name of its setting. The map sweeps nothing
/// where either time is zero: a key the table holds stays pinned for ever,
/// which the rule says with its largest number.
fn pin_times(
    (idle_setting, max_idle_secs): (&'static str, u64),
    (sweep_setting, eviction_interval_secs): (&'static str, u64),
) -> Result<(u32, u32), RoutingSettingsError> {
    if max_idle_secs == 0 || eviction_interval_secs == 0 {
        return Ok((u32::MAX, u32::MAX));
    }
    Ok((
        seconds(idle_setting, max_idle_secs)?,
        seconds(sweep_setting, eviction_interval_secs)?,
    ))
}

/// An index as a side names it: its kind, entry lifetime, size and sweep
/// interval.
type IndexNumbers = (IndexKind, u32, u64, u32);

/// What the sides of a document share. The document holds each once, so the
/// first side to name one sets it, and a side that names another value is
/// refused. A label's side shares no index: its own stands under its model
/// ([`label_side`]).
#[derive(Default)]
struct Shared<'a> {
    block_size: Option<usize>,
    boundaries: Option<&'a [usize]>,
    /// The index of the settings' own sides.
    index: Option<IndexNumbers>,
    /// What the sides of the binding being written share.
    bound: Bound,
}

/// Settings gathered from the sides of one binding. Its keyed sides
/// contribute to the spec's one list of key sources ([`KeyLists`]).
#[derive(Default)]
struct Bound {
    /// The manual policy's sweep interval, idle time and assignment.
    manual: Option<(u64, u64, Assignment)>,
    /// The sides the manual policy runs, by name. Its rule names the one
    /// side of a pair that runs it where the other runs another policy.
    manual_sides: Vec<&'static str>,
    /// The plan has an encode side. No session rule places an item, so
    /// the manual policy's rule and the sticky override's each place the
    /// plan's other sides alone.
    encode_side: bool,
    /// The sides whose keyed requests the sticky override places
    /// ([`override_places`]), by name. With the override on, a side that
    /// is not among them reads the routing key itself, or is the encode
    /// side, which reads none.
    overridden: Vec<&'static str>,
    /// The sources each keyed side reads a request's key from, under the
    /// side's policy.
    keys: Vec<(&'static str, RoutingKeySpec)>,
    /// The block size a side of the binding names.
    block_size: Option<usize>,
    /// The depth in tokens of each prefix ring a side of the binding
    /// places by. A ring counts its key in the view's blocks and names no
    /// size ([`rings_keep_their_depths`]).
    rings: Vec<u32>,
}

/// A value as the configuration spells it.
fn spelled<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|unspelled| unspelled.to_string())
}

fn share<T: PartialEq + Serialize>(
    held: &mut Option<T>,
    value: T,
    setting: &'static str,
) -> Result<(), RoutingSettingsError> {
    match held {
        Some(held) if *held != value => Err(unsupported(
            setting,
            format!("{} and {}", spelled(held), spelled(&value)),
            "two sides name two values and the document holds one for every side",
        )),
        Some(_) | None => {
            *held = Some(value);
            Ok(())
        }
    }
}

impl Shared<'_> {
    /// Writes what the sides named into the places the document holds once.
    fn write(self, document: &mut PolicySpec) -> Result<(), RoutingSettingsError> {
        if let Some(block_size) = self.block_size {
            document.view.block_size = unless(
                narrow("block_size", block_size)?,
                Gates::default().block_size,
            );
        }
        if let Some(boundaries) = self.boundaries {
            document.view.boundaries = boundaries
                .iter()
                .map(|at| narrow("cache_boundaries", *at))
                .collect::<Result<_, _>>()?;
        }
        let index = self.index.map(index_spec);
        if let Some(index) = index.and_then(|index| unless(index, IndexSpec::default())) {
            document.index.insert("*".to_string(), index);
        }
        Ok(())
    }
}

/// The index a side names, as the document says it.
fn index_spec((kind, ttl_s, max_size, sweep_s): IndexNumbers) -> IndexSpec {
    // The gateway's own policy trims its index at its sweep alone, and
    // sweeps nothing at an interval of zero: that index is never trimmed.
    // The document's cadence and size both start at one, so its longest
    // cadence and its largest size say it. No sweep falls inside a
    // process's life, and no write meets the bound.
    // An index of kind hash keeps its named size at that interval too: its
    // record of sent prefixes is trimmed at its own write, the least used
    // end first, and waits for no sweep. The size is the record's alone. A
    // placement map a host lends in the record's place is held to no
    // size. Its host's periodic sweep drops the keys whose holders are
    // all past their lifetime, and the gateway starts no sweep at that
    // cadence.
    let (max_size, sweep_s) = match (sweep_s, kind) {
        (0, IndexKind::Hash) => (max_size, u32::MAX),
        (0, _) => (u64::MAX, u32::MAX),
        _ => (max_size, sweep_s),
    };
    IndexSpec {
        kind,
        ttl_s,
        max_size,
        sweep_s,
    }
}

impl Bound {
    /// Writes what the sides named into their binding, a plan of `sides`
    /// profiles. The headers the manual policy reads are the view's too,
    /// and so are the headers of a key the sticky override places.
    ///
    /// The manual policy's rule places every side of the plan the policy
    /// runs, and never an encode side: a single request's side, the two
    /// sides of a pair, or one of the two, with an encode side ahead of
    /// them or with none. Where the policy runs one side of a pair, the
    /// rule names that side and covers it alone. The other side is placed
    /// by its own profile, as the gateway's own routing places each side
    /// by its own policy. Beside a side the sticky override places, one
    /// manual side is refused: a binding names one rule.
    ///
    /// The sticky override's rule places the sides the override places,
    /// and never an encode side either: a single request's side, or a
    /// pair's, with an encode side ahead of them or with none.
    ///
    /// `key` is the spec's one list of key sources and where the document
    /// writes it ([`KeyLists::one_key`]). The binding itself names none: a
    /// rule of the manual policy names the list's headers where the view
    /// does not. Either rule is written among `rules`, the document's own,
    /// and the binding names it ([`named_rule`]).
    fn write(
        self,
        config: &RoutingSettings,
        sides: usize,
        binding: &mut BindingSpec,
        view_headers: &mut Vec<String>,
        key: &OneKey,
        rules: &mut BTreeMap<String, SessionsSpec>,
    ) -> Result<(), RoutingSettingsError> {
        let Some((eviction_interval_secs, max_idle_secs, assignment_mode)) = self.manual else {
            if !self.overridden.is_empty() {
                // The gateway's sticky map places a role at a time. It
                // asks the role's policy, and leaves the role to one
                // that keeps the key's handling to itself: `manual` and
                // `consistent_hashing`
                // (`model_gateway/src/policies/registry.rs`,
                // `sticky_for`). No side is `manual` here, and a pair
                // with one such side is refused below. Beside a side
                // under `consistent_hashing` the rule names the side
                // the override places, and covers it alone.
                //
                // The map has no role for an encoder, so the rule
                // places every side of the plan but an encode side, as
                // the manual policy's does.
                let placed = sides - usize::from(self.encode_side);
                let named = (self.overridden.len() < placed).then(|| {
                    self.overridden
                        .iter()
                        .map(|&side| side.to_owned())
                        .collect()
                });
                let rule = SessionsSpec {
                    sides: named,
                    ..override_rule(config)?
                };
                binding.sessions = Some(named_rule(rules, "sticky", rule));
                // The rule's cap counts a key's requests on a worker by
                // the key's text, which a header hands where the view
                // lists it. The view lists the session's sources alone.
                // Beside a side left to its own policy the spec's list
                // holds that side's client sources and its target source
                // too ([`KeyLists::read_list`]). The rule reads none of them,
                // and the check refuses `cookie` in the view.
                *view_headers = key.list.as_ref().map(session_headers).unwrap_or_default();
            }
            return Ok(());
        };
        // The rule covers every side the manual policy runs. One of a
        // pair's two is named in it, and the other side reads its key,
        // where it reads one, by its own profile.
        let pair = sides - usize::from(self.encode_side);
        let named = if self.manual_sides.len() < pair {
            if !self.overridden.is_empty() {
                return Err(unsupported(
                    "routing_key_override.enabled",
                    true,
                    "the sticky sessions' rule and the manual policy's rule would stand on the two sides of one pair, and a binding holds one rule: run the manual policy on both sides, run consistent_hashing in its place, or switch the override off",
                ));
            }
            let named = self.manual_sides.iter().map(|&side| side.to_owned());
            Some(named.collect())
        } else {
            None
        };
        let list = key.list.as_ref().ok_or(RoutingSettingsError::NoPart {
            policy: "manual",
            part: "key sources",
        })?;
        // The rule reads the session's sources alone, and the view lists
        // them alone. Beside a side under the hash ring the spec's list
        // holds that side's client sources and its target source too
        // ([`KeyLists::read_list`]). The rule reads none of them.
        let headers = session_headers(list);
        // The rule's own two fields say a list of headers, each at the
        // default length. Where the view writes the list as its block the
        // rule names no header ([`KeyLists::one_key`]).
        let by_rule = !key.in_view;
        let sticky_header = headers
            .first()
            .filter(|_| by_rule)
            .cloned()
            .unwrap_or_default();
        let (ttl_s, sweep_s) = pin_times(
            ("max_idle_secs", max_idle_secs),
            ("eviction_interval_secs", eviction_interval_secs),
        )?;
        view_headers.clone_from(&headers);
        // The manual preset's own rule is the one the settings are written
        // into, for a pair of presets too. It keeps the preset's word of a
        // request the rule places, the profile's own: the gateway's
        // `manual` policy places a keyed request itself
        // (`model_gateway/src/policies/registry.rs`, `sticky_for`), and
        // no stage counts under its picker.
        let rule = SessionsSpec {
            sticky_header,
            // One header is the sticky header alone, and the rule lists none.
            headers: if by_rule && headers.len() > 1 {
                headers
            } else {
                Vec::new()
            },
            ttl_s,
            sweep_s,
            assignment: assignment_mode,
            sides: named,
            ..manual::sessions()
        };
        binding.sessions = Some(named_rule(rules, "manual", rule));
        Ok(())
    }
}

/// The name `rule` stands under among `rules`, a document's sticky rules.
/// It is written there under `base` where no rule like it stands yet, and
/// under `base` with a number behind it where another rule holds that name.
/// So a document writes a rule once, and each binding that follows the
/// rule names it.
fn named_rule(
    rules: &mut BTreeMap<String, SessionsSpec>,
    base: &str,
    rule: SessionsSpec,
) -> String {
    let mut name = base.to_owned();
    // Each name that is passed holds another rule, so the walk ends within
    // the count of the document's rules.
    for next in 2_usize.. {
        match rules.get(&name) {
            Some(held) if *held == rule => return name,
            Some(_) => name = format!("{base}_{next}"),
            None => break,
        }
    }
    rules.insert(name.clone(), rule);
    name
}

/// The spec's one list of key sources, and where the document writes it.
struct OneKey {
    /// The list, where a side of the document reads a key from a source.
    list: Option<RoutingKeySpec>,
    /// Whether the view writes the list as its `routing_key` block. Where
    /// it does not, the manual policy's rules name the list's headers
    /// themselves.
    in_view: bool,
}

/// What the keyed sides read so far of the spec's one list of key sources:
/// the settings' own bindings first, then each label's side, each side
/// read once ([`Self::read`]). A spec names its key's sources once, so the
/// view writes the list wherever a rule's two fields cannot say it for
/// every side that reads it. The manual policy's rules can name plain
/// headers when no other policy's side reads them. The view holds the
/// list for a ring or the sticky override. A rule names a header of its
/// own in no spec whose view writes the block, so the manual policy's
/// rules then name none. A side whose policy reads no key states nothing:
/// a key is read by a ring, a rule or a canary alone, and such a side has
/// none.
///
/// A policy that reads a key from the configured headers alone names no
/// source where none is configured. A binding whose keyed sides all stand
/// so reads no key, and its ring places by the prompt alone. It stands
/// beside the manual policy's rules, which name their own headers. It
/// stands in no spec whose view writes the block: every binding's
/// requests read that block, and its ring would place by a key that its
/// policy never read.
#[derive(Default)]
struct KeyLists {
    /// The first policy that named a source, with the longest list that
    /// agrees with its own.
    named: Option<(&'static str, RoutingKeySpec)>,
    /// The first policy of a binding whose keyed sides name no source.
    unnamed: Option<&'static str>,
    /// The first policy whose list the view writes: a list that a rule's
    /// two fields cannot say, or one of a binding that holds no rule.
    in_view: Option<&'static str>,
}

impl KeyLists {
    /// Reads the keyed sides of each binding of `bindings`, in their
    /// order, and takes their lists out of them. The view's block is held
    /// to its bound where these sides are the first to ask the view for
    /// it: every list that agrees with it names the same session sources.
    fn read<'a>(
        &mut self,
        bindings: impl IntoIterator<Item = &'a mut Bound>,
        config: &RoutingSettings,
    ) -> Result<(), RoutingSettingsError> {
        let written = self.in_view.is_some();
        for bound in bindings {
            self.read_binding(bound)?;
        }
        match &self.named {
            Some((_, list)) if self.in_view.is_some() && !written => within_a_block(list, config),
            _ => Ok(()),
        }
    }

    /// Reads the keyed sides of one binding. A binding's sides name one
    /// list: a side that names no source beside one that names some is
    /// refused by the two policies, in the order their sides are read.
    fn read_binding(&mut self, bound: &mut Bound) -> Result<(), RoutingSettingsError> {
        let by_rule = bound.manual.is_some();
        let (mut silent, mut speaking) = (None, None);
        for (policy, list) in mem::take(&mut bound.keys) {
            let (own, other) = if list.sources.is_empty() {
                (&mut silent, speaking)
            } else {
                (&mut speaking, silent)
            };
            if let Some(other) = other {
                return Err(two_lists(other, policy));
            }
            own.get_or_insert(policy);
            if !list.sources.is_empty() {
                self.read_list(policy, list, by_rule)?;
            }
        }
        silent.map_or(Ok(()), |policy| self.read_none(policy))
    }

    /// Reads one side's list of sources, under `policy`. `by_rule` says
    /// that the side's binding holds the manual policy's rule, which names
    /// a list of plain headers itself. Any other list is the view's to
    /// write, and no binding that names no source stands beside it.
    ///
    /// The lists are held to the same session sources. Client sources are
    /// the hash ring's alone, and no other side's stage reads their key, so
    /// the spec takes them from the side that names them, and its target
    /// source with them.
    fn read_list(
        &mut self,
        policy: &'static str,
        list: RoutingKeySpec,
        by_rule: bool,
    ) -> Result<(), RoutingSettingsError> {
        let plain = |source: &KeySourceSpec| {
            !source.rid && source.max_bytes.is_none() && !source.client && !source.target
        };
        if !(by_rule && !list.strip_lineage && list.sources.iter().all(plain)) {
            if let Some(unnamed) = self.unnamed {
                return Err(two_lists(unnamed, policy));
            }
            self.in_view.get_or_insert(policy);
        }
        let Some((first, key)) = &mut self.named else {
            self.named = Some((policy, list));
            return Ok(());
        };
        let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
        let same = list.strip_lineage == key.strip_lineage
            && (list.sources.iter().filter(of_session)).eq(key.sources.iter().filter(of_session));
        if !same {
            return Err(two_lists(first, policy));
        }
        if list.sources.len() > key.sources.len() {
            *key = list;
        }
        Ok(())
    }

    /// Reads a binding whose keyed sides name no source, under the first
    /// of their policies: it stands in no spec whose view writes the block.
    fn read_none(&mut self, policy: &'static str) -> Result<(), RoutingSettingsError> {
        if let Some(view) = self.in_view {
            return Err(two_lists(view, policy));
        }
        self.unnamed.get_or_insert(policy);
        Ok(())
    }

    /// The spec's one key, once every side is read: the list, and whether
    /// the view writes it.
    fn one_key(self) -> OneKey {
        OneKey {
            list: self.named.map(|(_, list)| list),
            in_view: self.in_view.is_some(),
        }
    }
}

/// The refusal of two policies whose sides read two lists of key sources,
/// in the order their sides are read: a spec names one list.
fn two_lists(first: &str, second: &str) -> RoutingSettingsError {
    unsupported(
        "policy",
        format!("{first} and {second}"),
        "the two sides read two lists of key sources and a spec names one",
    )
}

/// The headers of a list's session sources, in their order: what a rule
/// reads of the list, and what the view lists of it.
fn session_headers(key: &RoutingKeySpec) -> Vec<String> {
    let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
    let named = key.sources.iter().filter(of_session);
    named.filter_map(|source| source.header.clone()).collect()
}

/// The view's `routing_key` block holds eight sources at most, its client
/// sources and its target source not counted.
fn within_a_block(
    key: &RoutingKeySpec,
    config: &RoutingSettings,
) -> Result<(), RoutingSettingsError> {
    let of_session = |source: &&KeySourceSpec| !source.client && !source.target;
    if key.sources.iter().filter(of_session).count() > MAX_KEY_SOURCES {
        return Err(unsupported(
            "routing_key_override.headers",
            spelled(&config.routing_key_override.headers),
            "a spec names eight sources of its key at most",
        ));
    }
    Ok(())
}

/// The two headers the hash ring reads as a client's key, in its order.
const CLIENT_HEADERS: [&str; 2] = ["x-forwarded-for", "cookie"];

/// The sources a keyed policy reads a request's routing key from, in the
/// order it reads them, as the view's `routing_key` block names them: an
/// empty list where the policy reads a key and no source is configured.
/// `None` for a policy that reads no key.
///
/// - Every keyed policy reads the configured headers first, lowercase and
///   each once.
/// - `manual` and `consistent_hashing` read the routing key header behind
///   them. Under the override they read the request's own id behind that,
///   and every source loses its turn and retry suffixes.
/// - `prefix_hash` reads the configured headers alone. Under the override
///   it reads the request's own id behind them, each source without its
///   turn and retry suffixes, and the binding's session rule pins that key
///   ([`override_places`]).
/// - `random`, `round_robin`, `power_of_two`, `least_load`, `passthrough`,
///   `bucket` and `cache_aware` read no key themselves. Under the override
///   they read one ([`override_places`]):
///   the configured headers, then the request's own id, each without its
///   turn and retry suffixes. The binding's session rule pins that key
///   ([`override_rule`]).
///
/// One read has no document yet and is refused by the setting's name:
/// under the override the gateway reads the routing key header as sent
/// where no configured header names it, while a block strips every source
/// or none. A gateway of many routers reads a key as a gateway of one
/// router does: its routers share one sticky map
/// (`model_gateway/src/routers/factory.rs`, `create_igw_routers`).
///
/// `consistent_hashing` also names its two client headers as client
/// sources: a key from them places a request that carries no session key,
/// and lifts no overload veto. A configured `x-forwarded-for` is named both
/// ways, as the gateway reads it: within the cap as a session's key, and
/// whole as a client's.
///
/// A `consistent_hashing` side supplies the spec's target header
/// ([`target_source`]). Every binding reads the same target source, and
/// a request's profile decides whether the number holds it: a single
/// request's own, and each side's of a pair. So the number holds the
/// requests of a `consistent_hashing` side alone, as the gateway's
/// policies read the header.
fn key_sources(
    policy: &PolicySettings,
    config: &RoutingSettings,
) -> Result<Option<RoutingKeySpec>, RoutingSettingsError> {
    let overridden = config.routing_key_override.enabled;
    let hint = match policy {
        PolicySettings::Manual { .. } | PolicySettings::ConsistentHashing => true,
        PolicySettings::PrefixHash { .. } if !overridden => false,
        _ if override_places(policy, config) => false,
        // Each kind is named: a new one builds once its answer is written.
        // The override places every kind listed here (`override_places`),
        // so one lands here with the override off, where it reads no key.
        // `prefix_hash` never lands here: it reads the configured headers
        // above. A kind the override did not place would bind no session
        // rule and no key under it, so it is refused by the setting's name.
        PolicySettings::PrefixHash { .. }
        | PolicySettings::Random
        | PolicySettings::RoundRobin
        | PolicySettings::Passthrough
        | PolicySettings::CacheAware { .. }
        | PolicySettings::PowerOfTwo { .. }
        | PolicySettings::LeastLoad { .. }
        | PolicySettings::Bucket { .. } => {
            return if overridden {
                Err(unsupported(
                    "routing_key_override.enabled",
                    true,
                    "the sticky sessions' rule has no document under this policy yet",
                ))
            } else {
                Ok(None)
            };
        }
    };
    let header = |name: &str, client| KeySourceSpec {
        header: Some(name.to_string()),
        client,
        ..KeySourceSpec::default()
    };
    let reads = |sources: &[KeySourceSpec], name: &str| {
        sources
            .iter()
            .any(|source| source.header.as_deref() == Some(name))
    };
    let mut sources: Vec<KeySourceSpec> = Vec::new();
    for name in &config.routing_key_override.headers {
        let name = name.to_ascii_lowercase();
        if !reads(&sources, &name) {
            sources.push(header(&name, false));
        }
    }
    if hint && !reads(&sources, MANUAL_SESSION_HEADER) {
        if overridden {
            return Err(unsupported(
                "routing_key_override.headers",
                spelled(&config.routing_key_override.headers),
                "under the override the routing key header is read as sent behind these headers, and a spec strips every source or none",
            ));
        }
        sources.push(header(MANUAL_SESSION_HEADER, false));
    }
    if overridden {
        sources.push(KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        });
    }
    if matches!(policy, PolicySettings::ConsistentHashing) {
        sources.extend(CLIENT_HEADERS.map(|name| header(name, true)));
        sources.push(target_source());
    }
    Ok(Some(RoutingKeySpec {
        sources,
        strip_lineage: overridden,
    }))
}

/// Whether the binding's session rule places a keyed request of `policy`
/// ([`override_rule`]): the sticky override is on, and the gateway's
/// sticky map places the policy's keyed requests. It does for every
/// policy but `manual` and `consistent_hashing`, which place by the key
/// themselves. Of the others `prefix_hash` alone has a stage that reads a
/// key, and every other places a request by nothing its key hands it.
///
/// - `prefix_hash` hashes the key a header handed in its prompt's place,
///   and no key the request's own id handed: it places that request by
///   its prompt (`model_gateway/src/policies/prefix_hash.rs:384`,
///   `:387-412`). The gateway asks the policy for a key's first request
///   and for a key at its pin's cap
///   (`model_gateway/src/policies/registry.rs:832`, `:803`), and hands
///   it the header's key without its turn and retry suffixes (`:646`).
///   This crate's ring does the same in a gateway's own process, where
///   the one call says that a key is the id's
///   ([`RequestFacts::session_key_from_rid`](crate::engine::RequestFacts::session_key_from_rid)).
///   A gateway's frame says it to a served controller. The frame of a
///   host older than that field says nothing, and its controller's ring
///   places the request by the key its id handed.
/// - `random` draws.
/// - `round_robin` takes turns. The gateway asks one policy object for a
///   request with no key, for a key's first request and for a key at its
///   pin's cap (`model_gateway/src/policies/registry.rs:722`, `:832`,
///   `:803`), so the three take the turns of one rotation, and a request
///   that follows its pin takes none (`:794-797`). The rotation is the
///   list's own, by row, and where the row's worker takes no request, the
///   rotation of the workers that do
///   (`model_gateway/src/policies/round_robin.rs:142-168`). This crate's
///   stage turns the same two for the three.
/// - `power_of_two` and `least_load` compare workers by load. Both score
///   a worker by its report and by the requests the policy placed on it
///   since. A request the rule placed is none of those: the rule keeps it
///   from the profile ([`override_rule`]), so in a gateway's own process
///   no stage hears its dispatch (`lease_events::stages_hear`), as the
///   gateway's policy hears of no request its sticky map placed
///   (`model_gateway/src/policies/registry.rs:794-797`). Both read such a
///   request in the count of requests the gateway holds on the worker. A
///   controller keeps the rule's word on the lease it files, and tells no
///   stage that dispatch either.
/// - `passthrough` sends every request to the first worker that takes one.
/// - `bucket` draws for a single request. Its stage places a prefill
///   decision by the sizes it booked and draws for every other. The
///   gateway's policy holds a bucket of sizes for the prefill workers of a
///   pair alone, and draws among single workers
///   (`model_gateway/src/policies/registry.rs:1716-1727`,
///   `model_gateway/src/policies/bucket.rs:186-191`). It books a
///   request's size where it is asked for the prefill (`:178-181`), and
///   it is not asked behind a pin (`registry.rs:794-797`). The stage books
///   a decision it hears issued, and it hears none the rule placed alone
///   ([`override_rule`]).
/// - `cache_aware` reads who was sent a prompt. The gateway's policy writes
///   a prompt where it placed the request, and it is not asked behind a pin
///   its sticky map followed nor for a key the map's own assignment placed
///   (`model_gateway/src/policies/registry.rs:794-797`, `:814`, `:840`).
///   In a gateway's own process the record of sent prefixes, or a token
///   tree or a placement map the host lends, takes a prompt behind a
///   request the profile's stages place, as under the policy alone, and
///   behind none the rule places alone: the rule keeps those from the
///   profile ([`override_rule`]), and the record's writes read that word
///   (`lease_events::stages_hear`). A controller's decision is this
///   engine's, so its record follows the word too.
fn override_places(policy: &PolicySettings, config: &RoutingSettings) -> bool {
    config.routing_key_override.enabled && placed_by_the_rule(policy)
}

/// Whether `policy` is one the sticky override's rule places a keyed
/// request for, where the override is on ([`override_places`] says why of
/// each).
fn placed_by_the_rule(policy: &PolicySettings) -> bool {
    matches!(
        policy,
        PolicySettings::PrefixHash { .. }
            | PolicySettings::Random
            | PolicySettings::RoundRobin
            | PolicySettings::PowerOfTwo { .. }
            | PolicySettings::LeastLoad { .. }
            | PolicySettings::Passthrough
            | PolicySettings::Bucket { .. }
            | PolicySettings::CacheAware { .. }
    )
}

/// Whether the sticky override places one of the settings' own policies
/// in a gateway of many routers: the override is on there, and the main
/// policy or a side of the pair is one its rule places. Before the rule
/// had a document under many routers such a gateway said its mode's own
/// document, or none. So the plan of two families binds more there than
/// the gateway's document bound before it, and that plan is checked: the
/// controller's check takes its document, or the mode's own plan stands
/// ([`RoutingSettings::policy_document`]).
///
/// It answers for the settings' own policies: a label is written into the
/// plan that stands, and decides none. It reads four of the settings and
/// takes them as they are: the mode, the main policy, whether the override
/// is on, and whether the gateway is one of many routers.
pub(super) fn override_lands(
    mode: &ModeSettings,
    main: &PolicySettings,
    overridden: bool,
    many_routers: bool,
) -> bool {
    let policies = [main, mode.prefill_policy(main), mode.decode_policy(main)];
    many_routers && overridden && policies.into_iter().any(placed_by_the_rule)
}

/// The requests of one key a worker carries under the sticky override
/// before the key's next request is placed again: the number of the
/// gateway's own sticky map.
const OVERRIDE_INFLIGHT_CAP: u16 = 2;

/// The session rule the sticky override places a keyed request by, as the
/// gateway's own sticky map keeps a key:
///
/// - A key's first request is placed by the override's assignment: the
///   policy's own stages under `delegate`, its default.
/// - A worker carries two requests of one key. The next is placed again,
///   and the key's pin moves only to another worker under that count.
/// - Where a key's worker stops taking requests, the worker placed next
///   leads the key's pins under `delegate`. Under the map's own
///   assignments it joins behind the first, which leads again once it
///   takes requests.
/// - An idle key is forgotten after the override's idle time, at its
///   sweep, and never where either time is zero ([`pin_times`]): the
///   override keeps its keys in the manual policy's own map.
/// - A request the rule places alone is kept from the profile
///   ([`RulePlaced::Untold`]): the gateway's policy hears of no request
///   its sticky map placed
///   (`model_gateway/src/policies/registry.rs:794-797`). No other rule
///   these settings write says so.
///
/// The rule names no header: the view's `routing_key` block lists the
/// key's sources ([`key_sources`]). It stands on a single request's
/// binding, on a pair's, and on a binding of three sides, where it places
/// the pair's two sides and no item. A pair may hold one side under
/// `consistent_hashing`, which keeps the key's handling to itself. The
/// binding's rule then names the other side and covers it alone (the
/// rule's `sides`), under either plan. A pair with that policy on both
/// sides gets no rule, and one with a `manual` side beside a side the
/// override places is refused.
fn override_rule(config: &RoutingSettings) -> Result<SessionsSpec, RoutingSettingsError> {
    let sticky = &config.routing_key_override;
    let (ttl_s, sweep_s) = pin_times(
        ("routing_key_override.max_idle_secs", sticky.max_idle_secs),
        (
            "routing_key_override.eviction_interval_secs",
            sticky.eviction_interval_secs,
        ),
    )?;
    Ok(SessionsSpec {
        sticky_header: String::new(),
        headers: Vec::new(),
        ttl_s,
        sweep_s,
        assignment: sticky.assignment_mode,
        inflight_cap: OVERRIDE_INFLIGHT_CAP,
        issue_session_id: false,
        recovery: match sticky.assignment_mode {
            Assignment::Delegate => Recovery::Latest,
            Assignment::Random | Assignment::MinLoad | Assignment::MinGroup => Recovery::Original,
        },
        rule_placed: RulePlaced::Untold,
        sides: None,
    })
}

/// The gateway's overload thresholds as load limits: each threshold a limit
/// of its own, under one admission a plan, over the roles that plan fills.
/// Every binding names its plan's admission. The view reads a report up to
/// three polls of `poll_ms` old. A worker over a limit is back as soon as
/// it is under it, as a worker's threshold had it: no reopen band. Nothing
/// is written with both thresholds at none.
fn write_overload_limits(
    (waiting, usage): (Option<usize>, Option<f64>),
    poll_ms: u64,
    document: &mut PolicySpec,
) {
    let limits: Vec<AdmissionLoadLimit> = [
        waiting.map(|waiting| {
            let waiting = u32::try_from(waiting).unwrap_or(u32::MAX);
            AdmissionLoadLimit::on_one("load.queued", f64::from(waiting))
        }),
        usage.map(|usage| {
            let permille = threshold_permille(usage);
            AdmissionLoadLimit::on_one("load.active_kv_permille", f64::from(permille))
        }),
    ]
    .into_iter()
    .flatten()
    .map(|limit| AdmissionLoadLimit {
        reopen_at_percent: 100.0,
        ..limit
    })
    .collect();
    if limits.is_empty() {
        return;
    }
    let age = poll_ms.saturating_mul(3);
    document.view.max_report_age_ms = Some(age.clamp(1, u64::from(MAX_LOAD_REPORT_AGE_MS)));
    for binding in &mut document.bindings {
        let plan = binding.plan.unwrap_or_default();
        let name = format!("worker_load_{}", plan.name().replace('-', "_"));
        let roles = plan
            .sides()
            .iter()
            .map(|role| ((*role).to_owned(), limits.clone()));
        document
            .admissions
            .entry(name.clone())
            .or_insert_with(|| Admission {
                load_limits: roles.collect(),
                ..Admission::default()
            });
        binding.admission = Some(name);
    }
}
