use std::{
    net::TcpListener,
    process::{Command, Stdio},
};

const BIN: &str = env!("CARGO_BIN_EXE_mock-worker");

#[test]
fn the_binary_refuses_bad_timing_flags_before_binding_any_port() {
    let held = TcpListener::bind("127.0.0.1:0").expect("hold a port");
    let held_port = held
        .local_addr()
        .expect("listener address")
        .port()
        .to_string();
    let dir = tempfile::tempdir().expect("temp dir");
    let bad_cal = dir.path().join("bad-cal.json");
    std::fs::write(
        &bad_cal,
        r#"{"prefill_table_ms": [[1, 10], [16, 20]], "decode_table_vs_batch_ms": [[1, 1e30], [8, 7]]}"#,
    )
    .expect("write bad calibration");
    let fit_arg = format!("fit:{}", bad_cal.display());

    let cases: &[(&[&str], &str)] = &[
        (
            &["--timing", "linear", "--decode-base-ms", "1e30"],
            "--decode-base-ms",
        ),
        (
            &["--timing", "linear", "--decode-per-req-ms", "-1"],
            "--decode-per-req-ms",
        ),
        (
            &["--timing", "linear", "--prefill-tps", "0.5"],
            "--prefill-tps",
        ),
        (&["--request-overhead-ms", "NaN"], "--request-overhead-ms"),
        (
            &[
                "--global-l3-blocks",
                "16",
                "--global-l3-ms-per-token",
                "1e30",
            ],
            "--global-l3-ms-per-token",
        ),
        (
            &["--timing", "polynomial", "--prefill-poly", "1e30,0,0"],
            "--prefill-poly",
        ),
        (
            &["--timing", "polynomial", "--decode-poly", "NaN,0,0"],
            "--decode-poly",
        ),
        (&["--timing", fit_arg.as_str()], "decode_table_vs_batch_ms"),
    ];
    for (extra, needle) in cases {
        let output = Command::new(BIN)
            .args([
                "--host",
                "127.0.0.1",
                "--http-base-port",
                &held_port,
                "--http-count",
                "1",
                "--engine",
                "realistic",
            ])
            .args(*extra)
            .stdin(Stdio::null())
            .output()
            .expect("run the mock worker");
        assert_eq!(output.status.code(), Some(2), "{extra:?}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stderr.contains(needle), "{extra:?}: stderr={stderr:?}");
        assert!(
            !stdout.contains("started") && !stdout.contains("bind"),
            "{extra:?}: must not bind any port, stdout={stdout:?}"
        );
    }
    drop(held);
}
