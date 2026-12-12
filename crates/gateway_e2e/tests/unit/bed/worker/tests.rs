use super::*;

#[test]
fn a_mock_workers_command_binds_it_to_loopback() {
    let worker = cell::Worker {
        name: "only".to_string(),
        args: vec!["--engine".to_string(), "realistic".to_string()],
        wire: None,
        role: None,
        ranks: None,
        provider: None,
        joins: None,
    };
    let command = mock_worker(Path::new("mock"), &worker, (7001, 7002));
    let words: Vec<String> = command
        .as_std()
        .get_args()
        .map(|word| word.to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        words,
        [
            "--host",
            HOST,
            "--http-base-port",
            "7001",
            "--http-count",
            "1",
            "--admin-port",
            "7002",
            "--engine",
            "realistic"
        ]
    );
}
