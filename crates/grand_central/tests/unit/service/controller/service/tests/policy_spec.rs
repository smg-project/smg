use super::*;

#[tokio::test]
async fn the_read_call_answers_the_standing_document_once_a_source_applied_one() {
    let (_elector, _standing, control) = service(&[Scope::Control]);
    let (_elector, _standing, gateway) = service(&[Scope::Gateway]);
    for service in [&control, &gateway] {
        service
            .shared
            .generations
            .apply(LEAST_LOAD.into(), Format::Yaml)
            .expect("a valid document");
    }
    let read = |generation| from("operator-a", proto::GetPolicySpecRequest { generation });

    let answer = control
        .get_policy_spec(read(0))
        .await
        .expect("the standing document")
        .into_inner();
    assert_eq!(answer.generation, 1);
    assert_eq!(answer.document, LEAST_LOAD.as_bytes());
    assert_eq!(answer.format, "yaml");
    assert!(answer.digest.starts_with("sha256:"), "{}", answer.digest);

    let older = control.get_policy_spec(read(4)).await.expect_err("refused");
    assert_eq!(older.code(), Code::NotFound);
    assert_eq!(
        older.message(),
        "no document is held for generation 4: the spec source's document is generation 1, generation 1 stands, and the standing generation's document alone is retained"
    );

    let unplaced = control
        .get_policy_spec(Request::new(proto::GetPolicySpecRequest::default()))
        .await
        .expect_err("refused");
    assert_eq!(unplaced.code(), Code::Unauthenticated);
    let denied = gateway.get_policy_spec(read(0)).await.expect_err("refused");
    assert_eq!(denied.code(), Code::PermissionDenied);
}

const NOWHERE: &str =
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [nowhere]\n    pick: random\n";

#[tokio::test]
async fn a_dry_run_answers_its_documents_verdict_and_applies_nothing() {
    let (_elector, _standing, control) = sourced(true);
    let standing = control.shared.generations.standing();
    let standing_digest = standing.1.expect("a digest").to_string();

    let would = control
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "yaml", ""))
        .await
        .expect("a verdict")
        .into_inner();
    assert!(would.accepted && would.read_only, "{would:?}");
    assert_eq!(would.generation, 2);
    assert!(would.digest.starts_with("sha256:"), "{would:?}");
    assert_ne!(would.digest, standing_digest);
    assert!(would.issues.is_empty(), "{would:?}");
    let feed = would.needs.expect("the needs diff");
    let before = feed.before.expect("the feed before");
    assert_eq!(before.models.len(), 4, "{before:?}");
    assert!(
        before
            .models
            .iter()
            .all(|row| row.model == "*" && row.loads),
        "{before:?}"
    );
    assert_eq!(feed.after, Some(proto::NeedsSummary::default()));

    let json = br#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}}}"#;
    let guarded = control
        .apply_policy_spec(apply(
            proto::ApplyMode::DryRun,
            json.as_slice(),
            "json",
            &standing_digest,
        ))
        .await
        .expect("a verdict")
        .into_inner();
    assert!(guarded.accepted, "{guarded:?}");
    assert_eq!(guarded.generation, 2, "the first dry run reserved nothing");

    let unread = control
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, "{", "json", ""))
        .await
        .expect("a verdict")
        .into_inner();
    let [issue] = unread.issues.as_slice() else {
        panic!("one issue: {unread:?}")
    };
    assert!(
        issue.message.starts_with("not a policy spec in json: "),
        "{issue:?}"
    );

    let refused = control
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, NOWHERE, "yaml", ""))
        .await
        .expect("a verdict")
        .into_inner();
    assert!(!refused.accepted && refused.read_only, "{refused:?}");
    assert!(refused.needs.is_none(), "{refused:?}");
    assert_eq!(
        (refused.generation, refused.digest.as_str()),
        (1, standing_digest.as_str())
    );
    let [issue] = refused.issues.as_slice() else {
        panic!("one issue: {refused:?}")
    };
    assert_eq!(issue.field_path, "profiles.default.filter");
    assert_eq!(
        issue.message,
        "profile \"default\": unknown filter \"nowhere\""
    );

    assert_eq!(control.shared.generations.standing(), standing);
}

#[tokio::test]
async fn a_dry_run_names_the_field_a_registered_filters_factory_refuses() {
    #[derive(Debug, serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct MinFree {
        slots: u32,
    }

    impl crate::engine::Filter for MinFree {
        fn name(&self) -> &'static str {
            "min-free"
        }

        fn keep(
            &self,
            _: &crate::engine::RequestFacts<'_>,
            candidate: &crate::engine::Candidate,
            _: &crate::engine::Constraints<'_>,
        ) -> bool {
            candidate.in_flight.saturating_add(self.slots) <= 8
        }
    }

    const FIELD: &str = "profiles.default.filter[1].min-free.slots";
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("min-free", |build| {
            let rule: MinFree = build.params()?;
            if rule.slots == 0 {
                return Err(crate::stages::StageError::bad(
                    "slots",
                    rule.slots,
                    "above zero",
                ));
            }
            Ok(Box::new(rule))
        })
        .expect("a free name");
    let (_elector, _standing, control) = electing_in(true, catalog);
    control
        .shared
        .generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    let standing = control.shared.generations.standing();
    let dry_run = |slots: u32| {
        let document = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy, {{ min-free: {{ slots: {slots} }} }}]\n    pick: random\n"
        );
        apply(proto::ApplyMode::DryRun, document, "yaml", "")
    };

    let would = control
        .apply_policy_spec(dry_run(2))
        .await
        .expect("a verdict")
        .into_inner();
    assert!(would.accepted, "{would:?}");

    let refused = control
        .apply_policy_spec(dry_run(0))
        .await
        .expect("a verdict")
        .into_inner();
    assert!(!refused.accepted, "{refused:?}");
    let [issue] = refused.issues.as_slice() else {
        panic!("one issue: {refused:?}")
    };
    assert_eq!(issue.field_path, FIELD);
    assert_eq!(issue.message, format!("{FIELD} = 0 is not above zero"));
    assert_eq!(control.shared.generations.standing(), standing);
}

#[tokio::test]
async fn the_dry_run_call_names_the_binding_that_differs_on_the_overload_switch() {
    const FIELD: &str = "bindings[1].overload.enabled";
    const OFF: &str = "    overload:\n      enabled: false\n";
    let (_elector, _standing, control) = sourced(true);
    let check = |second: &str| {
        let head = "apiVersion: smg.policy/v1\nprofiles:\n  p:\n    pick: random\nbindings:\n";
        let first = format!("  - match:\n      model: chat/*\n    profile: p\n{OFF}");
        let document = format!("{head}{first}  - profile: p\n{second}");
        control.apply_policy_spec(apply(proto::ApplyMode::DryRun, document, "yaml", ""))
    };
    let agreed = check(OFF).await.expect("an answer").into_inner();
    assert!(agreed.accepted && agreed.read_only, "{agreed:?}");
    assert_eq!(agreed.generation, 2);
    let refused = check("").await.expect("an answer").into_inner();
    assert!(!refused.accepted && refused.read_only, "{refused:?}");
    assert_eq!(refused.generation, 1, "the standing generation stays");
    let [issue] = refused.issues.as_slice() else {
        panic!("one issue: {refused:?}")
    };
    assert_eq!(issue.field_path, FIELD);
    assert_eq!(
        issue.message,
        format!("{FIELD} = true is not the false bindings[0] says, by its block or the block's default: a controller builds its workers with one default set of overload thresholds, so the bindings of its document say one word")
    );
    assert_eq!(control.shared.generations.generation(), 1);
}

#[tokio::test]
async fn a_spec_call_is_refused_until_the_store_stands_in_its_term() {
    let (mut elector, standing, control) = sourced(false);
    elector.lead_at(Instant::now());
    standing.send_replace(saw(IDENTITY, 1));
    let stands = control.shared.generations.standing();
    let early = control
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "yaml", ""))
        .await
        .expect_err("refused");
    assert_eq!(
        (early.code(), early.message()),
        (Code::Unavailable, super::super::NOT_IN_TERM)
    );
    for write in [
        control
            .apply_policy_spec(apply(proto::ApplyMode::Enforce, RANDOM, "yaml", ""))
            .await,
        control
            .apply_policy_spec(apply(proto::ApplyMode::Audit, RANDOM, "yaml", ""))
            .await,
        control
            .rollback_policy_spec(from("operator-a", proto::RollbackRequest { generation: 1 }))
            .await,
    ] {
        let refused = write.expect_err("refused");
        assert_eq!(refused.code(), Code::Unimplemented, "{refused:?}");
    }
    assert_eq!(control.shared.generations.standing(), stands);

    control.shared.store.set_term(1);
    let answer = control
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "yaml", ""))
        .await
        .expect("an answer")
        .into_inner();
    assert!(answer.accepted && answer.read_only, "{answer:?}");
    assert_eq!(control.shared.generations.standing(), stands);
}

#[tokio::test]
async fn the_checks_of_a_dry_run_call_run_in_one_order() {
    let (_elector, _standing, follower) = sourced(false);
    let (_elector, _standing, leader) = sourced(true);
    let unstated = proto::ApplyMode::Unspecified;

    let unplaced = follower
        .apply_policy_spec(Request::new(proto::ApplyRequest::default()))
        .await
        .expect_err("refused");
    assert_eq!(unplaced.code(), Code::Unauthenticated);

    for mode in [unstated.into(), 99] {
        let refused = leader
            .apply_policy_spec(apply(mode, RANDOM, "yaml", ""))
            .await
            .expect_err("refused");
        assert_eq!(refused.code(), Code::InvalidArgument);
        assert_eq!(refused.message(), "mode: state APPLY_MODE_DRY_RUN");
    }

    for mode in [proto::ApplyMode::Enforce, proto::ApplyMode::Audit] {
        let refused = leader
            .apply_policy_spec(apply(mode, RANDOM, "yaml", "sha256:another"))
            .await
            .expect_err("write mode refused");
        assert_eq!(refused.code(), Code::Unimplemented, "{mode:?}: {refused:?}");
    }

    let not_leading = follower
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "yaml", ""))
        .await
        .expect_err("refused");
    assert_eq!(not_leading.code(), Code::FailedPrecondition);
    assert_eq!(not_leading.message(), "this replica does not lead");

    for (document, format) in [(RANDOM, "yaml"), (NOWHERE, "yaml"), (RANDOM, "toml")] {
        let guarded = leader
            .apply_policy_spec(apply(
                proto::ApplyMode::DryRun,
                document,
                format,
                "sha256:another",
            ))
            .await
            .expect_err("refused");
        assert_eq!(guarded.code(), Code::FailedPrecondition);
        assert!(
            guarded
                .message()
                .starts_with("expected_digest: generation 1 stands with digest sha256:"),
            "{}",
            guarded.message()
        );
    }

    let form = leader
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "toml", ""))
        .await
        .expect_err("refused");
    assert_eq!(form.code(), Code::InvalidArgument);
    assert_eq!(form.message(), "format: name yaml or json");
}

#[tokio::test]
async fn a_second_call_of_a_dry_run_waits_its_turn() {
    use crate::service::controller::policy::generations::tests::{gate, gated, Gate, Gated};

    gate!(Here);
    let gate = Here::gate();
    let (_elector, _standing, mut control) = sourced(true);
    let door = gated::<Here>();
    door.apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("a valid document");
    Arc::get_mut(&mut control.shared)
        .expect("the service alone holds it")
        .generations = door;
    let run = |document: &'static str| {
        control.apply_policy_spec(apply(proto::ApplyMode::DryRun, document, "yaml", ""))
    };
    gate.arm();
    let beside = async {
        let entered = gate.entered_a_pace_on().await;
        gate.release();
        entered
    };
    let (first, second, entered) = tokio::join!(run(RANDOM), run(NOWHERE), beside);
    assert_eq!(entered, 1, "a second call's pass ran beside the first");
    assert!(first.expect("an answer").into_inner().accepted);
    assert!(!second.expect("an answer").into_inner().accepted);
}

#[test]
fn a_dry_run_let_in_nowhere_is_told_to_ask_again() {
    use crate::service::controller::policy::generations::Unanswered;

    let full = unanswered(Unanswered::Full);
    assert_eq!(full.code(), Code::ResourceExhausted);
    assert_eq!(
        full.message(),
        "32 dry runs wait their turn: ask again later"
    );
}

#[tokio::test]
async fn the_read_call_lists_each_standing_sessions_answer_to_a_pushed_document() {
    use crate::service::controller::gateways::SpecAnswer;

    let (_elector, _standing, control) = sourced(true);
    let now = Instant::now();
    let term = control.shared.leading(now).expect("the bed leads");
    let seat = |subject: &str| {
        let gateway = told(subject).gateway();
        let seated = control.shared.welcome(gateway, subject, term, now);
        seated.expect("a seat")
    };
    let rows = || async {
        let read = from("operator-a", proto::GetPolicySpecRequest::default());
        let answer = control.get_policy_spec(read).await;
        answer.expect("the standing document").into_inner().acks
    };
    let row = |gateway_id: &str, generation, accepted, error: &str| proto::GatewayAckRow {
        gateway_id: gateway_id.to_owned(),
        generation,
        accepted,
        error: error.to_owned(),
    };

    let (ahead, behind, silent) = (seat("gateway-b"), seat("gateway-a"), seat("gateway-c"));
    assert_eq!(rows().await, []);

    let took = SpecAnswer {
        generation: 1,
        accepted: true,
        error: String::new(),
    };
    let refusal = SpecAnswer {
        generation: 7,
        accepted: false,
        error: "no such stage".to_owned(),
    };
    assert!(ahead.answered(took));
    assert!(behind.answered(refusal.clone()));
    let refused = row("gateway-a", 7, false, "no such stage");
    let both = [refused.clone(), row("gateway-b", 1, true, "")];
    assert_eq!(rows().await, both);

    assert!(!behind.answered(refusal.clone()));
    let (replaced, newer) = (silent, seat("gateway-c"));
    assert!(!replaced.answered(refusal));
    assert_eq!(rows().await, both);

    drop(ahead);
    assert_eq!(rows().await, [refused]);
    drop((behind, replaced, newer));
    assert_eq!(rows().await, []);
}

#[tokio::test]
async fn enforce_audit_and_rollback_are_refused_unimplemented_while_read_and_dry_run_succeed() {
    let (_elector, _standing, leader) = sourced(true);
    let standing = leader.shared.generations.standing();
    let standing_digest = standing.1.expect("a digest").to_string();

    let read = leader
        .get_policy_spec(from("operator-a", proto::GetPolicySpecRequest::default()))
        .await
        .expect("GetPolicySpec succeeds")
        .into_inner();
    assert_eq!(
        (read.generation, read.digest.as_str()),
        (1, standing_digest.as_str())
    );

    let dry = leader
        .apply_policy_spec(apply(
            proto::ApplyMode::DryRun,
            RANDOM,
            "yaml",
            &standing_digest,
        ))
        .await
        .expect("ApplyPolicySpec dry-run succeeds")
        .into_inner();
    assert!(dry.accepted && dry.read_only, "{dry:?}");
    assert_eq!(dry.generation, 2);

    for mode in [proto::ApplyMode::Enforce, proto::ApplyMode::Audit] {
        let refused = leader
            .apply_policy_spec(apply(mode, RANDOM, "yaml", ""))
            .await
            .expect_err("write mode refused");
        assert_eq!(refused.code(), Code::Unimplemented, "{mode:?}: {refused:?}");
    }
    let rolled = leader
        .rollback_policy_spec(from("operator-a", proto::RollbackRequest { generation: 1 }))
        .await
        .expect_err("rollback refused");
    assert_eq!(rolled.code(), Code::Unimplemented, "{rolled:?}");
    assert_eq!(leader.shared.generations.standing(), standing);

    let (_elector, _standing, follower) = sourced(false);
    for mode in [proto::ApplyMode::Enforce, proto::ApplyMode::Audit] {
        let refused = follower
            .apply_policy_spec(apply(mode, RANDOM, "yaml", ""))
            .await
            .expect_err("write mode refused on standby");
        assert_eq!(refused.code(), Code::Unimplemented, "{mode:?}: {refused:?}");
    }
    let rolled = follower
        .rollback_policy_spec(from("operator-a", proto::RollbackRequest { generation: 1 }))
        .await
        .expect_err("rollback refused on standby");
    assert_eq!(rolled.code(), Code::Unimplemented, "{rolled:?}");
    let dry_on_follower = follower
        .apply_policy_spec(apply(proto::ApplyMode::DryRun, RANDOM, "yaml", ""))
        .await
        .expect_err("dry-run redirects off standby");
    assert_eq!(dry_on_follower.code(), Code::FailedPrecondition);
}

#[test]
fn shared_wires_membership_door_into_generations_reload() {
    use std::sync::mpsc as sync_mpsc;

    use crate::store::memory::seam;

    let (_elector, _standing, control) = service(&[Scope::Control]);
    let shared = Arc::clone(&control.shared);
    let door_probe = Arc::clone(&shared.door);
    let spawned = Arc::new(parking_lot::Mutex::new(None));
    let spawned_hook = Arc::clone(&spawned);
    seam::on_turn(move || {
        let (entered_tx, entered_rx) = sync_mpsc::channel();
        let (acquired_tx, acquired_rx) = sync_mpsc::channel();
        let door = Arc::clone(&door_probe);
        let handle = thread::spawn(move || {
            let _ = entered_tx.send(());
            door.in_turn(|| {
                let _ = acquired_tx.send(());
            });
        });
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("door thread started");
        assert!(
            acquired_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "Shared::new must wire MembershipCalls into Generations::stating"
        );
        *spawned_hook.lock() = Some((handle, acquired_rx));
    });

    shared
        .generations
        .apply(LEAST_LOAD.into(), Format::Yaml)
        .expect("spec applies");
    let (handle, acquired_rx) = spawned.lock().take().expect("seam ran during commit");
    acquired_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("door turn releases after apply");
    handle.join().expect("door thread finishes");
}
