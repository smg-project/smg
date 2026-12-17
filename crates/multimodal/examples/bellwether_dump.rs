//! Compare SMG image outputs with smg-project/bellwether fixtures by file name (`name`).
//! Use the same images and processor family. Flags override the variables listed by `--help`.
//! Give `--list` one path per line and `--config` the family's `preprocessor_config.json`.
//! Transparency defaults to `keep_alpha`. Use `composite_over_white` for vLLM reference lines.
//! Set `SMG_MM_THREADS=1` when splitting the list across processes.
//!
//! In `hash` mode (default), diff the JSON Lines in `--out` against the recorded lines.
//! Each successful image has SHA-256 digests of decoded RGB, unnormalized u8 patches (null
//! for float output) and the gateway's bf16 and f32 wire bytes. The grid is t, h, w or empty
//! if absent. Dimensions describe decoded pixels. Alpha refers to the input file.
//!
//! In `raw` mode, inspect the first differing element in the files under `--out`.
//! `meta.json` records the processor and replaces digests with each successful image's
//! `artifact` stem (see `artifact_stems`). Suffixes are `.rgb.raw`, `.bf16.raw`, `.f32.raw`
//! and, for u8 patches, `.u8.raw`.
//!
//! Per-image errors, including caught processing panics and raw artifact write failures,
//! yield `name`, `path` and `error` and processing continues. A completed dump exits 0.
//! Its last stderr line is `DUMP_DONE mode=<mode> processor=<name> ok=<n> err=<n>`.
//! Setup failures and errors writing JSON Lines or `meta.json` exit 1 with a stderr diagnostic.
//!
//! ```text
//! cargo run --release -p llm-multimodal --example bellwether_dump -- \
//!     --list corpus-50.txt --processor qwen3_vl --config preprocessor_config.json --out dump.jsonl
//! ```

use std::{
    collections::HashSet,
    env,
    error::Error,
    fmt::Write as _,
    fs::{self, File},
    io::{BufWriter, Cursor, Write},
    panic::{self, AssertUnwindSafe},
    path::{Path, PathBuf},
    process::ExitCode,
};

use image::{DynamicImage, ImageDecoder as _, ImageReader};
use llm_multimodal::{
    encoder_inputs::{EncoderDtype, EncoderInput, ModelSpecificValue},
    types::{ImageDetail, ImageFrame, ImageSize, ImageSource, TransparencyPolicy},
    vision::{
        processors::{
            MiniMaxM3VisionProcessor, MuseSparkVisionProcessor, Qwen2VLProcessor, Qwen3VLProcessor,
        },
        PreProcessorConfig, VisionPreProcessor,
    },
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Fault = Box<dyn Error>;

const PROCESSORS: &str = "qwen2_vl, qwen3_vl, minimax_m3, muse_spark";

const USAGE: &str = "bellwether_dump: SMG's media pipeline over a list of image files, one JSON line per image\n\
    \n\
    Options (each has an environment variable of the same meaning; the flag wins):\n\
    \x20 --list <file>        SMG_DUMP_LIST       the image files, one path per line\n\
    \x20 --out <path>         SMG_DUMP_OUT        hash: the JSON Lines file; raw: the output directory\n\
    \x20 --processor <name>   SMG_DUMP_PROCESSOR  qwen2_vl, qwen3_vl, minimax_m3 or muse_spark\n\
    \x20 --config <file>      SMG_DUMP_CONFIG     the family's preprocessor_config.json\n\
    \x20 --mode <hash|raw>    SMG_DUMP_MODE       hash unless given\n\
    \x20 --transparency <p>   SMG_DUMP_TRANSPARENCY  keep_alpha unless given, composite_over_white or drop_alpha\n\
    \x20 --help               this text";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Hash,
    Raw,
}

impl Mode {
    fn parse(name: &str) -> Result<Self, Fault> {
        match name {
            "hash" => Ok(Self::Hash),
            "raw" => Ok(Self::Raw),
            other => Err(format!("mode {other:?} is neither hash nor raw").into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Hash => "hash",
            Self::Raw => "raw",
        }
    }
}

struct Options {
    list: PathBuf,
    out: PathBuf,
    processor: String,
    config: PathBuf,
    mode: Mode,
    transparency: TransparencyPolicy,
}

impl Options {
    /// `None` when `--help` was asked for and printed.
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Self>, Fault> {
        let mut given: [Option<String>; 6] = Default::default();
        while let Some(arg) = args.next() {
            if arg == "--help" || arg == "-h" {
                usage();
                return Ok(None);
            }
            let slot = match arg.as_str() {
                "--list" => 0,
                "--out" => 1,
                "--processor" => 2,
                "--config" => 3,
                "--mode" => 4,
                "--transparency" => 5,
                other => return Err(format!("unknown argument {other:?}\n{USAGE}").into()),
            };
            let value = args
                .next()
                .ok_or_else(|| format!("{arg} takes a value\n{USAGE}"))?;
            given[slot] = Some(value);
        }
        let setting = |slot: usize, variable: &str, flag: &str| -> Result<String, Fault> {
            given[slot]
                .clone()
                .or_else(|| env::var(variable).ok())
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    format!("{variable} is not set and {flag} was not given\n{USAGE}").into()
                })
        };
        let mode = match given[4].clone().or_else(|| env::var("SMG_DUMP_MODE").ok()) {
            Some(name) if !name.is_empty() => Mode::parse(&name)?,
            _ => Mode::Hash,
        };
        let transparency = match given[5]
            .clone()
            .or_else(|| env::var("SMG_DUMP_TRANSPARENCY").ok())
        {
            Some(name) if !name.is_empty() => transparency_policy(&name)?,
            _ => TransparencyPolicy::KeepAlpha,
        };
        Ok(Some(Self {
            list: PathBuf::from(setting(0, "SMG_DUMP_LIST", "--list")?),
            out: PathBuf::from(setting(1, "SMG_DUMP_OUT", "--out")?),
            processor: setting(2, "SMG_DUMP_PROCESSOR", "--processor")?,
            config: PathBuf::from(setting(3, "SMG_DUMP_CONFIG", "--config")?),
            mode,
            transparency,
        }))
    }
}

fn transparency_policy(name: &str) -> Result<TransparencyPolicy, Fault> {
    [
        TransparencyPolicy::KeepAlpha,
        TransparencyPolicy::CompositeOverWhite,
        TransparencyPolicy::DropAlpha,
    ]
    .into_iter()
    .find(|policy| policy.as_str() == name)
    .ok_or_else(|| {
        format!("transparency {name:?} is none of keep_alpha, composite_over_white and drop_alpha")
            .into()
    })
}

#[expect(clippy::print_stdout, reason = "the usage text is what --help prints")]
fn usage() {
    println!("{USAGE}");
}

fn build_processor(
    name: &str,
    config: &PreProcessorConfig,
) -> Result<Box<dyn VisionPreProcessor>, Fault> {
    Ok(match name {
        "qwen2_vl" => Box::new(Qwen2VLProcessor::from_preprocessor_config(config)),
        "qwen3_vl" => Box::new(Qwen3VLProcessor::from_preprocessor_config(config)),
        "minimax_m3" => Box::new(MiniMaxM3VisionProcessor::from_preprocessor_config(config)?),
        // Muse Spark uses its default config here.
        "muse_spark" => Box::new(MuseSparkVisionProcessor::new()),
        other => return Err(format!("unknown processor {other:?}: one of {PROCESSORS}").into()),
    })
}

/// SHA-256 of `bytes` as lowercase hex, the digest the recorded fixtures carry.
fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            // Writing to a String cannot fail.
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

/// Match inline gateway decoding on first access, with EXIF orientation and no long-side cap.
/// Read alpha from the header before applying the transparency policy, which may drop it.
fn decode(
    bytes: Vec<u8>,
    transparency: TransparencyPolicy,
) -> Result<(DynamicImage, bool), String> {
    let (width, height, alpha) = {
        let decoder = ImageReader::new(Cursor::new(&bytes))
            .with_guessed_format()
            .map_err(|e| e.to_string())?
            .into_decoder()
            .map_err(|e| e.to_string())?;
        let (width, height) = decoder.dimensions();
        (width, height, decoder.color_type().has_alpha())
    };
    let frame = ImageFrame::encoded(
        bytes::Bytes::from(bytes),
        ImageDetail::Auto,
        ImageSource::InlineBytes,
        String::new(),
        ImageSize::new(width, height),
        None,
    )
    .with_transparency(transparency);
    let image = frame.image().cloned().map_err(|e| e.to_string())?;
    Ok((image, alpha))
}

struct Artifacts {
    width: u32,
    height: u32,
    alpha: bool,
    grid: Vec<i64>,
    shape: Vec<usize>,
    rgb: Vec<u8>,
    u8: Option<Vec<u8>>,
    bf16: Vec<u8>,
    f32: Vec<u8>,
}

impl Artifacts {
    fn describe(&self, name: &str, path: &str) -> Value {
        json!({
            "name": name,
            "path": path,
            "w": self.width,
            "h": self.height,
            "alpha": self.alpha,
            "grid": self.grid,
            "shape": self.shape,
        })
    }

    fn line(&self, name: &str, path: &str) -> Value {
        let mut line = self.describe(name, path);
        line["rgb_sha256"] = json!(sha256(&self.rgb));
        line["u8_sha256"] = json!(self.u8.as_deref().map(sha256));
        line["bf16_sha256"] = json!(sha256(&self.bf16));
        line["f32_sha256"] = json!(sha256(&self.f32));
        line
    }

    fn write(&self, dir: &Path, name: &str) -> Result<(), String> {
        let mut files = vec![
            (format!("{name}.rgb.raw"), &self.rgb),
            (format!("{name}.bf16.raw"), &self.bf16),
            (format!("{name}.f32.raw"), &self.f32),
        ];
        if let Some(u8) = &self.u8 {
            files.push((format!("{name}.u8.raw"), u8));
        }
        for (file, data) in files {
            let path = dir.join(file);
            fs::write(&path, data).map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(())
    }
}

fn grid(value: Option<&ModelSpecificValue>) -> Vec<i64> {
    match value {
        Some(ModelSpecificValue::IntTensor { data, .. }) => data.clone(),
        Some(ModelSpecificValue::UintTensor { data, .. }) => {
            data.iter().map(|&v| i64::from(v)).collect()
        }
        _ => Vec::new(),
    }
}

fn process(
    processor: &dyn VisionPreProcessor,
    bytes: Vec<u8>,
    transparency: TransparencyPolicy,
) -> Result<Artifacts, String> {
    let (image, alpha) = decode(bytes, transparency)?;
    let rgb = image.to_rgb8();
    let (width, height) = rgb.dimensions();
    let inputs = processor.preprocess(&[&image]).map_err(|e| e.to_string())?;
    let u8 = match &inputs.encoder_input {
        EncoderInput::U8 { patches, .. } => {
            Some(patches.as_standard_layout().iter().copied().collect())
        }
        // Wires keep patch layout, but only u8 wires store the patch values as pixel bytes.
        EncoderInput::Wire {
            bytes,
            dtype: EncoderDtype::Uint8,
            ..
        } => Some(bytes.clone()),
        EncoderInput::SharedWire {
            bytes,
            dtype: EncoderDtype::Uint8,
            ..
        } => Some(bytes.as_slice().to_vec()),
        EncoderInput::Wire { .. } | EncoderInput::SharedWire { .. } | EncoderInput::F32(_) => None,
    };
    Ok(Artifacts {
        width,
        height,
        alpha,
        grid: grid(inputs.model_specific.get("image_grid_thw")),
        shape: inputs.encoder_input.shape().to_vec(),
        rgb: rgb.into_raw(),
        u8,
        bf16: inputs.encoder_input.write_as(EncoderDtype::BFloat16),
        f32: inputs.encoder_input.write_as(EncoderDtype::Float32),
    })
}

fn one(
    processor: &dyn VisionPreProcessor,
    path: &Path,
    transparency: TransparencyPolicy,
) -> Result<Artifacts, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    match panic::catch_unwind(AssertUnwindSafe(|| process(processor, bytes, transparency))) {
        Ok(result) => result,
        Err(payload) => {
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            Err(format!("PANIC: {message}"))
        }
    }
}

fn listed(list: &Path) -> Result<Vec<(String, PathBuf)>, Fault> {
    let text = fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| {
            let path = PathBuf::from(line);
            let name = path.file_name().map_or_else(
                || line.to_string(),
                |name| name.to_string_lossy().into_owned(),
            );
            (name, path)
        })
        .collect())
}

/// Raw stems default to file names. If any repeat, prefix every name with its one-based
/// position so even a name like `1-x.png` cannot collide with a prefixed stem.
fn artifact_stems(names: &[String]) -> Vec<String> {
    let distinct: HashSet<&str> = names.iter().map(String::as_str).collect();
    if distinct.len() == names.len() {
        return names.to_vec();
    }
    names
        .iter()
        .enumerate()
        .map(|(index, name)| format!("{}-{name}", index + 1))
        .collect()
}

enum Sink {
    File(BufWriter<File>),
    Meta(Vec<Value>),
}

#[expect(
    clippy::print_stderr,
    reason = "a setup fault is the example's diagnostic output"
)]
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(fault) => {
            eprintln!("bellwether_dump: {fault}");
            ExitCode::FAILURE
        }
    }
}

#[expect(
    clippy::print_stderr,
    reason = "the run's summary line is the example's diagnostic output"
)]
fn run() -> Result<(), Fault> {
    let Some(options) = Options::parse(env::args().skip(1))? else {
        return Ok(());
    };
    let config_text = fs::read_to_string(&options.config)
        .map_err(|e| format!("{}: {e}", options.config.display()))?;
    let config = PreProcessorConfig::from_json(&config_text)
        .map_err(|e| format!("{}: {e}", options.config.display()))?;
    let processor = build_processor(&options.processor, &config)?;
    let images = listed(&options.list)?;
    let mut sink = match options.mode {
        Mode::Hash => {
            let file = File::create(&options.out)
                .map_err(|e| format!("{}: {e}", options.out.display()))?;
            Sink::File(BufWriter::new(file))
        }
        Mode::Raw => {
            fs::create_dir_all(&options.out)
                .map_err(|e| format!("{}: {e}", options.out.display()))?;
            Sink::Meta(Vec::with_capacity(images.len()))
        }
    };
    let names: Vec<String> = images.iter().map(|(name, _)| name.clone()).collect();
    let stems = artifact_stems(&names);
    let (mut ok, mut failed) = (0usize, 0usize);
    for ((name, path), stem) in images.iter().zip(&stems) {
        let path_text = path.to_string_lossy();
        let result =
            one(processor.as_ref(), path, options.transparency).and_then(|artifacts| match options
                .mode
            {
                Mode::Hash => Ok(artifacts.line(name, &path_text)),
                Mode::Raw => artifacts.write(&options.out, stem).map(|()| {
                    let mut described = artifacts.describe(name, &path_text);
                    described["artifact"] = json!(stem);
                    described
                }),
            });
        let line = match result {
            Ok(line) => {
                ok += 1;
                line
            }
            Err(error) => {
                failed += 1;
                json!({"name": name, "path": path_text, "error": error})
            }
        };
        match &mut sink {
            Sink::File(file) => writeln!(file, "{line}")?,
            Sink::Meta(lines) => lines.push(line),
        }
    }
    match sink {
        Sink::File(mut file) => file.flush()?,
        Sink::Meta(lines) => {
            let meta = json!({"processor": options.processor, "images": lines});
            fs::write(options.out.join("meta.json"), serde_json::to_string(&meta)?)?;
        }
    }
    eprintln!(
        "DUMP_DONE mode={} processor={} ok={ok} err={failed}",
        options.mode.name(),
        options.processor
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| (*name).to_owned()).collect()
    }

    fn artifacts(byte: u8) -> Artifacts {
        Artifacts {
            width: 1,
            height: 1,
            alpha: false,
            grid: vec![1, 1, 1],
            shape: vec![1, 3],
            rgb: vec![byte; 3],
            u8: None,
            bf16: vec![byte; 6],
            f32: vec![byte; 12],
        }
    }

    #[test]
    fn distinct_names_are_the_stems() {
        assert_eq!(
            artifact_stems(&names(&["x.png", "y.png"])),
            ["x.png", "y.png"]
        );
    }

    #[test]
    fn a_shared_name_gives_every_file_its_position() {
        assert_eq!(
            artifact_stems(&names(&["x.png", "y.png", "x.png"])),
            ["1-x.png", "2-y.png", "3-x.png"]
        );
        let stems = artifact_stems(&names(&["x.png", "1-x.png", "x.png"]));
        assert_eq!(stems, ["1-x.png", "2-1-x.png", "3-x.png"]);
        assert_eq!(stems.iter().collect::<HashSet<_>>().len(), stems.len());
    }

    #[test]
    fn two_images_of_one_name_in_two_directories_write_two_sets_of_files() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let list = dir.path().join("list.txt");
        fs::write(&list, "a/same.png\nb/same.png\n").expect("the list");
        let listed = listed(&list).expect("two listed files");
        let names: Vec<String> = listed.iter().map(|(name, _)| name.clone()).collect();
        assert_eq!(names, ["same.png", "same.png"]);
        let stems = artifact_stems(&names);
        assert_eq!(stems, ["1-same.png", "2-same.png"]);
        let out = dir.path().join("raw");
        fs::create_dir_all(&out).expect("the output directory");
        artifacts(1)
            .write(&out, &stems[0])
            .expect("the first image's files");
        artifacts(2)
            .write(&out, &stems[1])
            .expect("the second image's files");
        assert_eq!(
            fs::read(out.join("1-same.png.rgb.raw")).expect("the first rgb"),
            vec![1; 3]
        );
        assert_eq!(
            fs::read(out.join("2-same.png.rgb.raw")).expect("the second rgb"),
            vec![2; 3]
        );
        assert_eq!(fs::read_dir(&out).expect("the output directory").count(), 6);
    }
}
