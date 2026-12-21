//! Run: `cargo +nightly run --release --example prepare -- <fixture tree> <out dir>`.

use std::{env, path::Path, process::ExitCode};

use symphony_fuzz::prepare;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let [_, fixtures, out] = args.as_slice() else {
        eprintln!("usage: prepare <fixture tree> <out dir>");
        return ExitCode::FAILURE;
    };
    match prepare(Path::new(fixtures), Path::new(out)) {
        Ok(prepared) => {
            for notice in &prepared.missing {
                eprintln!("prepare: skipping {notice}");
            }
            if prepared.seeds == 0 {
                eprintln!("prepare: no seeds: none of the groups is recorded under {fixtures}");
                return ExitCode::FAILURE;
            }
            println!(
                "prepare: {} dictionaries, {} seeds under {out}",
                prepared.dictionaries, prepared.seeds
            );
            ExitCode::SUCCESS
        }
        Err(why) => {
            eprintln!("prepare: {why}");
            ExitCode::FAILURE
        }
    }
}
