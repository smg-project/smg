//! Compare two `replay` output folders and print one `RESULT` line per measure.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "CLI stdout/stderr"
)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;
use mock_worker::fidelity::{self, RowCounts, Rows};

#[derive(Parser, Debug)]
#[command(about = "Compare two replay output folders and score mock fidelity")]
struct Args {
    #[arg(long)]
    reference: PathBuf,
    #[arg(long)]
    candidate: PathBuf,
    #[arg(long)]
    reference_repeat: Option<PathBuf>,
    #[arg(long = "max")]
    max_bounds: Vec<String>,
}

fn load(dir: &Path) -> Result<Rows, String> {
    let p = dir.join("requests.csv");
    let (pd, dd) = (p.display(), dir.display());
    let text = fs::read_to_string(&p)
        .map_err(|e| format!("cannot read {pd}: {e}; run `replay --out {dd} ...` first"))?;
    fidelity::parse_requests_csv(&text, &pd.to_string())
}

fn log_counts(label: &str, ref_label: &str, n: &RowCounts) {
    eprintln!(
        "{label} rows: {ref_label}={} {label}={} joined={} both_ok={} dropped({ref_label}_only={} other_only={} failed_either={})",
        n.reference_rows, n.candidate_rows, n.joined_rows, n.both_ok_rows,
        n.reference_rows - n.joined_rows, n.candidate_rows - n.joined_rows, n.joined_rows - n.both_ok_rows
    );
    let fmt_pairs = |xs: &[(&str, usize)]| {
        xs.iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    if !n.missing_cells.is_empty() {
        eprintln!(
            "{label} missing cells dropped: {}",
            fmt_pairs(&n.missing_cells)
        );
    }
    if !n.zero_ref_timing.is_empty() {
        eprintln!(
            "{label} zero-ref timing rows (undefined pct error): {}",
            fmt_pairs(&n.zero_ref_timing)
        );
    }
    let pm = n
        .missing_cells
        .iter()
        .find(|x| x.0 == "prompt_tokens")
        .map_or(0, |x| x.1);
    if n.prompt_tokens_mismatch_rows > 0 || pm > 0 {
        eprintln!(
            "warning ({label}): prompt_tokens differed on {} and missed on {pm} of {} ok joined rows; timing comparisons are unsound",
            n.prompt_tokens_mismatch_rows, n.both_ok_rows
        );
    }
}

fn run(args: &Args) -> Result<ExitCode, String> {
    let bounds = fidelity::parse_bounds(&args.max_bounds)?;
    let (r, c) = (load(&args.reference)?, load(&args.candidate)?);
    let rep = args.reference_repeat.as_deref().map(load).transpose()?;
    let report = fidelity::compare(&r, &c, rep.as_ref())?;
    log_counts("candidate", "reference", &report.counts);
    if let Some(rc) = &report.repeat_counts {
        log_counts("reference-repeat", "matched", rc);
        if rc.joined_rows < rc.reference_rows {
            eprintln!(
                "warning (reference-repeat): covered only {} of {} candidate-matched rows",
                rc.joined_rows, rc.reference_rows
            );
        }
        let no_noise: Vec<_> = report
            .measures
            .iter()
            .filter(|m| m.value.is_some() && m.noise.is_none())
            .map(|m| m.metric)
            .collect();
        if !no_noise.is_empty() {
            eprintln!(
                "warning (reference-repeat): noise is na for {}; see the reference-repeat lines above for missing, failed or zero-reference rows",
                no_noise.join(", ")
            );
        }
    }
    for m in &report.measures {
        println!("{}", fidelity::format_result_line(m));
    }
    let (code, failures) = fidelity::evaluate_gate(&report.measures, &bounds);
    for msg in failures {
        eprintln!("gate failed: {msg}");
    }
    Ok(ExitCode::from(code as u8))
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}
