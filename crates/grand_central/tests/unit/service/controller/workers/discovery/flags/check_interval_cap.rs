use super::*;

#[test]
fn discovery_check_interval_over_one_year_is_refused() -> Result<(), Box<dyn Error>> {
    const FLAG: &str = "--discovery-check-interval-secs";
    const YEAR: u64 = 31_536_000;
    const FILE: [&str; 4] = [
        "--discovery-provider",
        "file",
        "--discovery-file",
        "/tmp/w.json",
    ];
    let (year, over, most) = (
        YEAR.to_string(),
        (YEAR + 1).to_string(),
        u64::MAX.to_string(),
    );

    let flags = parse(&[&FILE[..], &[FLAG, &year]].concat())?;
    match flags
        .settings()?
        .expect("exact one-year interval is accepted")
    {
        DiscoveryConfig::File(config) => assert_eq!(config.check_interval_secs, YEAR),
        other => panic!("expected file config, got {other:?}"),
    }
    assert!(flags.configured(|_| None)?.is_some());

    for beyond in [&over, &most] {
        let refused = parse(&[&FILE[..], &[FLAG, beyond]].concat())?
            .configured(|_| None)
            .expect_err("interval over one year must be refused");
        assert!(
            matches!(
                &refused,
                ConfigError::DiscoveryFlag { flag, reason }
                    if *flag == FLAG && reason == "must be at most 31536000 (one year)"
            ),
            "{FLAG} {beyond}: {refused:?}"
        );
    }

    let zero = parse(&[&FILE[..], &[FLAG, "0"]].concat())?
        .configured(|_| None)
        .expect_err("zero interval must be refused");
    assert!(
        matches!(
            &zero,
            ConfigError::DiscoveryFlag { flag, reason }
                if *flag == FLAG && reason == "must be positive"
        ),
        "{zero:?}"
    );

    let companion = parse(&[FLAG, &over])?
        .configured(|_| None)
        .expect_err("missing provider still fails companion check");
    assert!(
        matches!(
            &companion,
            ConfigError::DiscoveryFlag { flag, reason }
                if *flag == FLAG && reason == "needs a discovery provider"
        ),
        "{companion:?}"
    );
    Ok(())
}
