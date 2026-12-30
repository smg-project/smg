use std::{io, path::PathBuf};

use anyhow::Result;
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
    calibrate::write_fit_output(&args.out, &fit, &mut io::stderr())
}
