use smg_service_discovery::DISCOVERY_PROVIDER_LABEL;

use super::*;

/// A `RegisterWorker` call's row is not the provider's, whatever labels the
/// call gave it, so a pass whose source lists it no more asks no removal.
#[tokio::test]
#[ignore = "finding: a pass asks the removal of a RegisterWorker row that bears the provider's label"]
async fn a_pass_asks_no_removal_of_a_register_calls_row_that_bears_the_providers_label(
) -> Result<(), Box<dyn Error>> {
    let mut bed = Bed::new()?;
    bed.file.publish(&[])?;
    let labels = BTreeMap::from([(DISCOVERY_PROVIDER_LABEL.to_owned(), "file".to_owned())]);
    let called = bed.row(WORKER, labels).expect("the call's row");
    assert_eq!(called.maker, Registrant::Control);
    assert!(bed.install_queue());
    bed.take()?;
    bed.run();

    let asked = bed.wait_for_job(0).await;
    bed.stop().await?;

    let removal = match asked {
        Some(Queued::Remove { url, .. }) => Some(url),
        _ => None,
    };
    assert_eq!(removal, None, "a pass asked the removal of a call's row");
    Ok(())
}
