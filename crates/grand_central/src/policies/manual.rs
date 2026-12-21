use crate::{
    document::spec::{
        Assignment, KeySourceSpec, ProfileSpec, Recovery, RulePlaced, SessionsSpec,
        MANUAL_SESSION_HEADER,
    },
    engine::{
        decision::Targets,
        framework::{Picker, TieBand},
        view::{Candidate, RequestFacts},
    },
    policies::standard_filters,
    stages::lifecycle::Lifecycle,
};

pub(crate) fn profile() -> ProfileSpec {
    ProfileSpec {
        filter: standard_filters(),
        score: vec![],
        pick: "manual".into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

pub(crate) fn sessions() -> SessionsSpec {
    SessionsSpec {
        ttl_s: 14_400,
        sweep_s: 60,
        assignment: Assignment::Random,
        inflight_cap: u16::MAX,
        issue_session_id: false,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Told,
        sides: None,
    }
}

pub(crate) fn key_sources<F: Fn(&str, bool) -> KeySourceSpec>(header: F) -> Vec<KeySourceSpec> {
    vec![header(MANUAL_SESSION_HEADER, false)]
}

pub(crate) fn view_headers() -> Vec<String> {
    vec![MANUAL_SESSION_HEADER.into()]
}

/// Ranks nothing, as the sessions rule places ([`Picker::by_assignment`]): asked to pick, as a
/// side's shadow asks its profile beside a side its profile ran, it declines.
#[derive(Debug, Default)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct Manual;

impl Lifecycle for Manual {}

impl Picker for Manual {
    fn name(&self) -> &'static str {
        "manual"
    }

    fn refuses_by_reports(&self) -> bool {
        false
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

    fn by_assignment(&self) -> bool {
        true
    }
}
