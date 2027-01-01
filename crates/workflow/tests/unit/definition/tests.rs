use serde::{Deserialize, Serialize};

use super::*;
use crate::types::{StepResult, WorkflowResult};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct TestData;

impl WorkflowData for TestData {
    fn workflow_type() -> &'static str {
        "definition-test"
    }
}

struct NoopExecutor;

#[async_trait::async_trait]
impl StepExecutor<TestData> for NoopExecutor {
    async fn execute(
        &self,
        _context: &mut WorkflowContext<TestData>,
    ) -> WorkflowResult<StepResult> {
        Ok(StepResult::Success)
    }
}

fn step(id: &str) -> StepDefinition<TestData> {
    StepDefinition::new(id, id, Arc::new(NoopExecutor))
}

#[test]
fn validate_deduplicates_reverse_deps_across_depends_on_and_depends_on_any() {
    let mut workflow = WorkflowDefinition::new("dedup", "Dedup Test")
        .add_step(step("a"))
        .add_step(step("b").depends_on(&["a", "a"]))
        .add_step(
            step("c")
                .depends_on(&["a", "b", "a"])
                .depends_on_any(&["a", "b", "a"]),
        )
        .add_step(step("d").depends_on_any(&["b", "b"]));

    workflow.validate().expect("valid DAG");

    assert_eq!(workflow.get_dependent_indices(&StepId::new("a")), &[1, 2]);
    assert_eq!(workflow.get_dependent_indices(&StepId::new("b")), &[2, 3]);
    assert_eq!(workflow.get_dependent_indices(&StepId::new("c")), &[]);
    assert_eq!(workflow.get_dependent_indices(&StepId::new("d")), &[]);
    assert_eq!(workflow.get_initial_step_indices(), &[0]);

    // Re-validating clears and rebuilds the same deduplicated indices.
    workflow.validate().expect("re-validation succeeds");
    assert_eq!(workflow.get_dependent_indices(&StepId::new("a")), &[1, 2]);
    assert_eq!(workflow.get_dependent_indices(&StepId::new("b")), &[2, 3]);
}

#[test]
fn validate_deduplicates_when_dependents_precede_dependency_and_still_rejects_invalid_dags() {
    let mut out_of_order = WorkflowDefinition::new("reverse-order", "Reverse Order")
        .add_step(step("child").depends_on(&["root", "root"]))
        .add_step(step("mid").depends_on(&["root"]).depends_on_any(&["root"]))
        .add_step(step("root"));

    out_of_order.validate().expect("valid reverse-order DAG");
    assert_eq!(
        out_of_order.get_dependent_indices(&StepId::new("root")),
        &[0, 1]
    );
    assert_eq!(out_of_order.get_initial_step_indices(), &[2]);

    let mut missing = WorkflowDefinition::new("missing", "Missing")
        .add_step(step("a").depends_on(&["ghost", "ghost"]));
    assert!(matches!(
        missing.validate(),
        Err(ValidationError::MissingDependency { .. })
    ));

    let mut cycle = WorkflowDefinition::new("cycle", "Cycle")
        .add_step(step("a").depends_on(&["b", "b"]))
        .add_step(step("b").depends_on_any(&["a", "a"]));
    assert!(matches!(
        cycle.validate(),
        Err(ValidationError::CycleDetected(_))
    ));
}
