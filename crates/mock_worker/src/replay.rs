#[cfg(unix)]
use std::os::unix::fs::OpenOptionsExt;
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{self, Write},
    path::Path,
    sync::{Mutex, PoisonError},
};

use serde_json::{json, Map, Number, Value};
use smg_grpc_client::tokenspeed_scheduler::tokenspeed_proto as ts;
use ts::sampling_params::Constraint;

pub(crate) fn append_owner_only(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    options.mode(0o600);
    options.open(path)
}

pub struct Capture {
    file: Mutex<File>,
}

impl Capture {
    pub fn open(path: &Path) -> io::Result<Self> {
        Ok(Self {
            file: Mutex::new(append_owner_only(path)?),
        })
    }

    /// Append `req` as one line. The line is in the file when this returns: `File` keeps no
    /// buffer of its own, so killing the process cannot lose it.
    pub fn record(&self, req: &ts::GenerateRequest) -> io::Result<()> {
        let mut line = serde_json::to_vec(&capture_json(req))?;
        line.push(b'\n');
        // One `write_all` under the lock keeps this worker's lines whole and in order. Append
        // mode writes at the current end, so workers sharing the file never overwrite it.
        let mut file = self.file.lock().unwrap_or_else(PoisonError::into_inner);
        file.write_all(&line)?;
        file.flush()
    }
}

fn capture_json(req: &ts::GenerateRequest) -> Value {
    let (input_ids, original_text) = match &req.tokenized {
        Some(tokenized) => (
            tokenized.input_ids.as_slice(),
            tokenized.original_text.as_str(),
        ),
        None => (&[][..], ""),
    };
    let unset = ts::SamplingParams::default();
    let sampling = req.sampling_params.as_ref().unwrap_or(&unset);
    let logit_bias: Map<String, Value> = sampling
        .logit_bias
        .iter()
        .collect::<BTreeMap<_, _>>()
        .into_iter()
        .map(|(token, bias)| (token.clone(), f32_json(*bias)))
        .collect();
    json!({
        "request_id": req.request_id,
        "input_ids": input_ids,
        "original_text": original_text,
        "stream": req.stream,
        "temperature": sampling.temperature.map(f32_json),
        "top_p": sampling.top_p.map(f32_json),
        "top_k": sampling.top_k,
        "min_p": sampling.min_p.map(f32_json),
        "repetition_penalty": sampling.repetition_penalty.map(f32_json),
        "frequency_penalty": sampling.frequency_penalty.map(f32_json),
        "presence_penalty": sampling.presence_penalty.map(f32_json),
        "max_new_tokens": sampling.max_new_tokens,
        "min_new_tokens": sampling.min_new_tokens,
        "stop": sampling.stop,
        "stop_token_ids": sampling.stop_token_ids,
        "ignore_eos": sampling.ignore_eos,
        "no_stop_trim": sampling.no_stop_trim,
        "skip_special_tokens": sampling.skip_special_tokens,
        "spaces_between_special_tokens": sampling.spaces_between_special_tokens,
        "n": sampling.n,
        "sampling_seed": sampling.sampling_seed,
        "logit_bias": logit_bias,
        "constraint": constraint_json(sampling.constraint.as_ref()),
        "return_logprob": req.return_logprob,
        "logprob_start_len": req.logprob_start_len,
        "top_logprobs_num": req.top_logprobs_num,
        "token_ids_logprob": req.token_ids_logprob,
        "has_custom_params": sampling.custom_params.is_some(),
        "has_mm_inputs": req.mm_inputs.is_some(),
        "has_encode_bootstrap_info": req.encode_bootstrap_info.is_some(),
        "has_kv_bootstrap_info": req.kv_bootstrap_info.is_some(),
        "has_data_parallel_rank": req.data_parallel_rank.is_some(),
        "has_peer_prefix_hint": req.peer_prefix_hint.is_some(),
    })
}

pub(crate) fn f32_json(value: f32) -> Value {
    let shortest = value.to_string();
    match shortest.parse::<f64>().ok().and_then(Number::from_f64) {
        Some(number) => Value::Number(number),
        None => Value::String(shortest),
    }
}

fn constraint_json(constraint: Option<&Constraint>) -> Value {
    let (kind, value) = match constraint {
        None => return Value::Null,
        Some(Constraint::Regex(value)) => ("regex", value),
        Some(Constraint::JsonSchema(value)) => ("json_schema", value),
        Some(Constraint::EbnfGrammar(value)) => ("ebnf_grammar", value),
        Some(Constraint::StructuralTag(value)) => ("structural_tag", value),
    };
    crate::grpc::constraint(kind, value.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_finite_floats_are_not_captured_as_unset() {
        assert_eq!(f32_json(f32::NAN), json!("NaN"));
        assert_eq!(f32_json(f32::INFINITY), json!("inf"));
        assert_eq!(f32_json(f32::NEG_INFINITY), json!("-inf"));
    }

    #[cfg(unix)]
    #[test]
    fn a_new_capture_file_is_owner_only() {
        use std::{fs, os::unix::fs::PermissionsExt};

        let dir = tempfile::tempdir().expect("temp dir");
        let mode = |path: &Path| {
            let mode = fs::metadata(path)
                .expect("capture file metadata")
                .permissions()
                .mode();
            format!("{:o}", mode & 0o777)
        };

        let created = dir.path().join("created.jsonl");
        Capture::open(&created).expect("create a capture file");
        assert_eq!(mode(&created), "600", "a new file is owner-only");

        let existing = dir.path().join("existing.jsonl");
        fs::write(&existing, b"").expect("create a file");
        fs::set_permissions(&existing, fs::Permissions::from_mode(0o644)).expect("chmod 644");
        Capture::open(&existing).expect("open an existing capture file");
        assert_eq!(mode(&existing), "644", "an existing file keeps its mode");
    }
}
