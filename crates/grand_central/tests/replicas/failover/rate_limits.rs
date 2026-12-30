use smg_grand_central::engine::fingerprint;

use super::*;

const LIMITED: &str = r#"apiVersion: smg.policy/v1
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    rate_limits:
      - { requests_per_minute: 1, mode: enforce }
bindings:
  - { match: { model: "*" }, profile: turns, admission: batch }
"#;

const NAMED_LIMITED: &str = r#"apiVersion: smg.policy/v1
tenants:
  team-a: {}
profiles:
  turns:
    filter: [healthy]
    pick: round-robin
admissions:
  batch:
    rate_limits:
      - tokens_per_minute: 100
        mode: enforce
        tenants:
          team-a: { tokens_per_minute: 200 }
bindings:
  - { match: { model: "*" }, profile: turns, admission: batch }
"#;

async fn ask(gateway: &mut Client, tenant: u64, id: u8) -> Result<Outcome, String> {
    ask_sized(gateway, tenant, id, 0).await
}

async fn ask_sized(
    gateway: &mut Client,
    tenant: u64,
    id: u8,
    tokens: u32,
) -> Result<Outcome, String> {
    let mut identity = Identity::default();
    identity.form = Some(Form::Hash(tenant));
    let mut facts = RequestFacts::default();
    MODEL.clone_into(&mut facts.model);
    facts.tenant = Some(identity);
    facts.budget_micros = 5_000_000;
    let mut request = DecideRequest::default();
    request.request_id = vec![id];
    request.body_tokens = tokens;
    request.facts = Some(facts);
    match gateway.decide(request).await {
        Ok(Answer::Decision(decision, _)) => decision
            .outcome
            .ok_or_else(|| "the decision missed its deadline".to_owned()),
        other => Err(format!("no decision: {other:?}")),
    }
}

fn refused(outcome: Outcome) {
    assert!(
        matches!(&outcome, Outcome::Shed(shed)
            if shed.reason() == proto::ShedReason::FlowLimit
                && shed.emptied_by == "admission-limit"
                && shed.amount() == proto::LimitAmount::Requests
                && shed.retry_after_secs > 0),
        "the tenant spent its only request: {outcome:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_killed_leaders_exhausted_tenant_stays_limited_on_its_successor() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_killed_leaders_exhausted_tenant_stays_limited_on_its_successor",
    ) {
        return;
    }
    let case = async {
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = folder.path().join("policy.yaml");
        std::fs::write(&spec, LIMITED).expect("the policy");
        let (mut leader, port) = first_under(slower(), &lease, &flags(&spec));
        let mut gateway = session_at(&leader).await.expect("the first replica leads");
        let term = gateway.term_floor();
        let mut door = GrandCentralClient::connect(format!("http://{}", leader.control))
            .await
            .expect("the control listener accepts");
        first_document(&mut door).await.expect("the limit applies");
        let (engine, _served) = mock_engine(1).await.expect("a mock engine");
        through_the_door(&mut door, engine).await.expect("a worker");

        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &flags(&spec),
        )
        .expect("the standby starts");
        assert!(reads(&standby, SYNCED, 1.0).await, "{}", standby.log());
        assert!(matches!(
            ask(&mut gateway, 7, 1).await.expect("a decision"),
            Outcome::Pick(_)
        ));
        refused(ask(&mut gateway, 7, 2).await.expect("a decision"));
        assert!(
            reads(&standby, "smg_policy_admission_rate_limit_counters", 1.0).await,
            "the standby installed the tenant's spending: {}",
            standby.log()
        );
        assert!(reads(&standby, SYNCED, 1.0).await, "{}", standby.log());
        leader.kill().expect("the kill");
        leader.exited().expect("the leader is gone");

        let mut promoted = session_behind_a_kill(&standby, slower())
            .await
            .expect("the standby leads");
        assert!(promoted.term_floor() > term);
        refused(ask(&mut promoted, 7, 3).await.expect("a decision"));
        assert!(matches!(
            ask(&mut promoted, 8, 4).await.expect("a decision"),
            Outcome::Pick(_)
        ));
        drop(promoted);
        standby.terminate().expect("the stop signal");
        assert!(standby.exited().expect("the standby stops").success());
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

fn refused_tokens(outcome: Outcome) {
    assert!(
        matches!(&outcome, Outcome::Shed(shed)
            if shed.reason() == proto::ShedReason::FlowLimit
                && shed.emptied_by == "admission-limit"
                && shed.amount() == proto::LimitAmount::Tokens
                && shed.retry_after_secs > 0),
        "expected token refusal with retry_after > 0: {outcome:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_killed_leaders_named_tenant_override_and_spending_survive_failover() {
    if !loopback_alias::answers_or_skip(
        STANDBY,
        "a_killed_leaders_named_tenant_override_and_spending_survive_failover",
    ) {
        return;
    }
    let case = async {
        let (team_a, team_b, team_c) = (
            fingerprint(b"team-a"),
            fingerprint(b"team-b"),
            fingerprint(b"team-c"),
        );
        let folder = replicas::lease_dir();
        let lease = folder.path().join("lease");
        let spec = folder.path().join("policy.yaml");
        std::fs::write(&spec, NAMED_LIMITED).expect("the policy");
        let (mut leader, port) = first_under(slower(), &lease, &flags(&spec));
        let mut gateway = session_at(&leader).await.expect("the first replica leads");
        let term = gateway.term_floor();
        let mut door = GrandCentralClient::connect(format!("http://{}", leader.control))
            .await
            .expect("the control listener accepts");
        first_document(&mut door).await.expect("the limit applies");
        let (engine, _served) = mock_engine(1).await.expect("a mock engine");
        through_the_door(&mut door, engine).await.expect("a worker");

        let mut standby = Replica::start_on(
            "fleet-standby",
            (STANDBY, port),
            Lease::File(&lease),
            slower(),
            &flags(&spec),
        )
        .expect("the standby starts");
        assert!(reads(&standby, SYNCED, 1.0).await, "{}", standby.log());
        // 160 of team-a's 200 tokens and 95 of team-b's 100 keep both constrained
        // across a 15 s lease failover (45 s and 51 s refill headroom).
        assert!(matches!(
            ask_sized(&mut gateway, team_a, 1, 160)
                .await
                .expect("a decision"),
            Outcome::Pick(_)
        ));
        assert!(matches!(
            ask_sized(&mut gateway, team_b, 2, 95)
                .await
                .expect("a decision"),
            Outcome::Pick(_)
        ));
        refused_tokens(
            ask_sized(&mut gateway, team_b, 3, 10)
                .await
                .expect("a decision"),
        );
        assert!(
            reads(&standby, "smg_policy_admission_rate_limit_counters", 2.0).await,
            "the standby installed both tenants' spending: {}",
            standby.log()
        );
        assert!(reads(&standby, SYNCED, 1.0).await, "{}", standby.log());
        leader.kill().expect("the kill");
        leader.exited().expect("the leader is gone");

        let mut promoted = session_behind_a_kill(&standby, slower())
            .await
            .expect("the standby leads");
        assert!(promoted.term_floor() > term);
        refused_tokens(
            ask_sized(&mut promoted, team_b, 4, 90)
                .await
                .expect("a decision"),
        );
        assert!(matches!(
            ask_sized(&mut promoted, team_a, 5, 40)
                .await
                .expect("a decision"),
            Outcome::Pick(_)
        ));
        refused_tokens(
            ask_sized(&mut promoted, team_a, 6, 150)
                .await
                .expect("a decision"),
        );
        assert!(matches!(
            ask_sized(&mut promoted, team_c, 7, 95)
                .await
                .expect("a decision"),
            Outcome::Pick(_)
        ));
        refused_tokens(
            ask_sized(&mut promoted, team_c, 8, 10)
                .await
                .expect("a decision"),
        );
        drop(promoted);
        standby.terminate().expect("the stop signal");
        assert!(standby.exited().expect("the standby stops").success());
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}
