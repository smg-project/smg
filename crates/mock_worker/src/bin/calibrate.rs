#![expect(clippy::print_stderr, reason = "CLI reports sweep progress on stderr")]

use std::{fs, io, path::PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use mock_worker::calibrate::{self, CalibrateConfig};

#[derive(Parser, Debug)]
#[command(about = "Measure an endpoint and write a mock-worker timing calibration JSON")]
struct Args {
    #[arg(long)]
    out: PathBuf,
    #[command(flatten)]
    cfg: CalibrateConfig,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let fit = calibrate::run(&args.cfg, &mut io::stderr()).await?;
    if let Some(dir) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let body = format!("{}\n", serde_json::to_string_pretty(&fit.json)?);
    fs::write(&args.out, body).with_context(|| format!("write {}", args.out.display()))?;
    eprintln!("wrote {}", args.out.display());
    Ok(())
}
