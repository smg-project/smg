use smg_service_discovery::DISCOVERY_PROVIDER_LABEL;

use super::*;

/// A `RegisterWorker` call's row is not the provider's, whatever labels the
/// call gave it, so a pass whose source lists it no more asks no removal.
#[tokio::test]
#[ignore = "finding: a pass asks the removal of a RegisterWorker row that bears the provider's label"]
async fn a_pass_asks_no_removal_of_a_register_calls_row_that_bears_the_providers_label(
) -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[OTHER])?;
    let labels = BTreeMap::from([(DISCOVERY_PROVIDER_LABEL.to_owned(), "file".to_owned())]);
    let called = bed.row(WORKER, labels).expect("the call's row");
    assert_eq!(called.maker, Registrant::Control);
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();

    // A pass asks its removals ahead of its additions, so the addition of
    // the listed address shows the pass is done.
    let added = until(WAIT, || {
        let queued = bed.jobs.queued();
        queued
            .iter()
            .any(|job| matches!(job, Queued::Add { spec, .. } if spec.url == OTHER))
            .then_some(queued)
    })
    .await;
    bed.stop().await?;

    let queued = added.expect("a pass that adds the listed address");
    let removals: Vec<&Queued> = queued
        .iter()
        .filter(|job| matches!(job, Queued::Remove { .. }))
        .collect();
    assert!(
        removals.is_empty(),
        "a pass asked the removal of a call's row"
    );
    Ok(())
}
