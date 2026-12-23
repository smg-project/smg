use std::{
    io::Write,
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Args;
use futures::StreamExt;
use serde_json::{json, Value};

use crate::engine::TimingModel;

const WORDS: [&str; 8] = [
    "time", "year", "people", "way", "day", "thing", "life", "world",
];

pub const DEFAULT_ANSWER_TOKENS: u32 = 8;

#[derive(Debug, Clone, Default)]
pub struct Measurements {
    pub prefill: Vec<(f64, f64)>,
    pub batched_prefill: Vec<(f64, f64)>,
    pub decode: Vec<(f64, f64)>,
    pub kv_capacity_tokens: Option<u64>,
    pub prefill_answer_tokens: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct FitOutput {
    pub json: Value,
    pub notes: Vec<String>,
}

#[derive(Args, Debug, Clone)]
pub struct CalibrateConfig {
    #[arg(long)]
    pub endpoint: String,
    #[arg(long, default_value = "mock-model")]
    pub model: String,
    #[arg(long, value_delimiter = ',', default_values_t = [128, 256, 512, 1024, 2048, 4096])]
    pub lengths: Vec<usize>,
    #[arg(long, default_value_t = 3)]
    pub repeats: usize,
    /// Output tokens requested per prefill sweep request (must be >= 1).
    #[arg(long, default_value_t = DEFAULT_ANSWER_TOKENS, value_parser = parse_answer_tokens)]
    pub answer_tokens: u32,
    #[arg(long)]
    pub kv_capacity_tokens: Option<u64>,
    #[arg(long, default_value_t = 120)]
    pub timeout_secs: u64,
    #[arg(long, value_parser = parse_json_object)]
    pub chat_template_kwargs: Option<Value>,
    #[arg(long)]
    pub seed: Option<u64>,
}

pub fn parse_answer_tokens(raw: &str) -> Result<u32, String> {
    match raw.trim().parse::<u32>() {
        Ok(0) => Err("answer-tokens must be at least 1, got 0".into()),
        Ok(v) => Ok(v),
        Err(_) => Err(format!(
            "answer-tokens must be a positive integer, got {raw}"
        )),
    }
}

pub fn parse_json_object(raw: &str) -> Result<Value, String> {
    match serde_json::from_str::<Value>(raw) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(format!("expected a JSON object, got {raw}")),
        Err(e) => Err(format!("not JSON: {e}")),
    }
}

pub fn median(values: &[f64]) -> Option<f64> {
    let mut xs: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    (n > 0).then(|| 0.5 * (xs[(n - 1) / 2] + xs[n / 2]))
}

fn finite(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    pts.iter()
        .copied()
        .filter(|p| p.0.is_finite() && p.1.is_finite())
        .collect()
}

/// Sort prefill points by token count and collapse repeated x via median.
pub fn fit_prefill_table(points: &[(f64, f64)]) -> Vec<[f64; 2]> {
    let mut pts: Vec<_> = finite(points)
        .into_iter()
        .filter_map(|(x, y)| (x >= 0.0).then_some((x + 0.0, y)))
        .collect();
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut out, mut i) = (Vec::new(), 0);
    while i < pts.len() {
        let (x0, start) = (pts[i].0, i);
        while i < pts.len() && (pts[i].0 - x0).abs() <= 1e-9 {
            i += 1;
        }
        let ys: Vec<f64> = pts[start..i].iter().map(|p| p.1).collect();
        if let Some(m) = median(&ys) {
            out.push([x0, m]);
        }
    }
    out
}

fn line_stats(pts: &[(f64, f64)]) -> (f64, f64, Option<f64>) {
    let n = pts.len() as f64;
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / n;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / n;
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    (mx, my, (sxx > 1e-12).then_some(sxy / sxx))
}

/// Least-squares line `[intercept, slope]` (slope >= 0); constant when x does not vary.
pub fn fit_line(points: &[(f64, f64)]) -> Option<([f64; 2], Option<String>)> {
    let pts = finite(points);
    if pts.is_empty() {
        return None;
    }
    let (mx, my, slope) = line_stats(&pts);
    let Some(raw) = slope else {
        let note = "batched prefill < 2 distinct totals: fitted constant".into();
        return Some(([my, 0.0], Some(note)));
    };
    let s = raw.max(0.0);
    Some(([my - s * mx, s], None))
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let piv = (col..3).max_by(|&r1, &r2| a[r1][col].abs().total_cmp(&a[r2][col].abs()))?;
        if a[piv][col].abs() <= 1e-18 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for row in (col + 1)..3 {
            let f = a[row][col] / a[col][col];
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let rem: f64 = ((row + 1)..3).map(|k| a[row][k] * x[k]).sum();
        x[row] = (b[row] - rem) / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Least-squares quadratic `[d, e, f]` over utilisation `u`; drops degree below 3 distinct `u`.
pub fn fit_poly2(points: &[(f64, f64)]) -> ([f64; 3], Option<String>) {
    let mut pts = finite(points);
    if pts.is_empty() {
        let msg = "no decode points: wrote default decode polynomial".into();
        return (TimingModel::POLY_DECODE, Some(msg));
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let distinct = pts
        .windows(2)
        .filter(|w| (w[1].0 - w[0].0).abs() > 1e-9)
        .count()
        + 1;
    let (mx, my, slope) = line_stats(&pts);
    let linear = slope.map_or([my, 0.0, 0.0], |e| [my - e * mx, e, 0.0]);
    if distinct < 2 {
        let msg = format!("decode < 3 distinct utilisations ({distinct}): fitted degree 0");
        return ([my, 0.0, 0.0], Some(msg));
    }
    if distinct == 2 {
        let msg = "decode < 3 distinct utilisations (2): fitted degree 1".into();
        return (linear, Some(msg));
    }
    // Center t = u - mx so the 3x3 normal matrix stays conditioned at small u.
    let (mut a, mut b) = ([[0.0; 3]; 3], [0.0; 3]);
    for &(u, y) in &pts {
        let p = [1.0, u - mx, (u - mx).powi(2)];
        for r in 0..3 {
            b[r] += p[r] * y;
            for c in 0..3 {
                a[r][c] += p[r] * p[c];
            }
        }
    }
    match solve_3x3(a, b) {
        Some([c0, c1, c2]) => ([c0 - c1 * mx + c2 * mx * mx, c1 - 2.0 * c2 * mx, c2], None),
        None => (
            linear,
            Some("decode normal equations singular: fitted degree 1".into()),
        ),
    }
}

pub fn fit_calibration(input: &Measurements) -> Result<FitOutput> {
    let table = fit_prefill_table(&input.prefill);
    ensure!(!table.is_empty(), "no prefill points measured");
    let mut notes = Vec::new();
    let ([d, e, f], decode_note) = fit_poly2(&input.decode);
    notes.extend(decode_note);
    let mut json = json!({
        "prefill_table_ms": table,
        "decode_fit_vs_utilisation_ms": {"d_ms": d, "e_ms_per_u": e, "f_ms_per_u2": f},
    });
    if table.len() == 1 {
        let a = table[0][1];
        json["prefill_fit_ms"] = json!({"a_ms": a, "b_ms_per_token": 0.0, "c_ms_per_token2": 0.0});
        notes.push("prefill < 2 distinct lengths: wrote constant prefill_fit_ms fallback".into());
    }
    if let Some(([b0, b1], note)) = fit_line(&input.batched_prefill) {
        json["prefill_pass_ms"] = json!({"intercept_ms": b0, "ms_per_token": b1});
        notes.extend(note);
    }
    if let Some(cap) = input.kv_capacity_tokens {
        json["kv_capacity_tokens"] = json!(cap);
    }
    if let Some(n) = input.prefill_answer_tokens {
        json["prefill_answer_tokens"] = json!(n);
    }
    Ok(FitOutput { json, notes })
}

pub fn resolve_uncached_tokens(usage: Option<(u32, u32)>, requested: usize) -> (u32, bool) {
    match usage {
        Some((p, c)) => (p.saturating_sub(c), false),
        None => (u32::try_from(requested).unwrap_or(u32::MAX), true),
    }
}

const MAX_SSE_EVENT_BYTES: usize = 1024 * 1024;

fn fresh_seed() -> u64 {
    static RUN_SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    nanos
        ^ RUN_SEQ
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn unique_prompt(seed: u64, nonce: u64, word_count: usize) -> String {
    let mut x = nonce
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed ^ 0xD1B5_4A32_D192_ED03);
    let mut out = format!("c{:016x}", splitmix64(x));
    for _ in 1..word_count {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        out.push(' ');
        out.push_str(WORDS[(splitmix64(x) % WORDS.len() as u64) as usize]);
    }
    out
}

#[expect(
    clippy::disallowed_methods,
    reason = "installs TLS crypto provider first"
)]
fn http_client(timeout: Duration) -> Result<reqwest::Client> {
    crate::tls::install_crypto_provider();
    Ok(reqwest::Client::builder().timeout(timeout).build()?)
}

#[derive(Default)]
struct SseStream {
    line_buf: Vec<u8>,
    skip_lf: bool,
    event_data: String,
    first_token: Option<Instant>,
    finish_signal: Option<Instant>,
    completion_tokens: Option<u64>,
    usage: Option<(u32, u32)>,
    saw_done: bool,
}

impl SseStream {
    fn feed_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        for &b in bytes {
            if self.skip_lf {
                self.skip_lf = false;
                if b == b'\n' {
                    continue;
                }
            }
            if b == b'\r' || b == b'\n' {
                self.skip_lf = b == b'\r';
                let raw = std::mem::take(&mut self.line_buf);
                self.feed_line(&String::from_utf8_lossy(&raw))?;
            } else {
                ensure!(
                    self.line_buf.len() < MAX_SSE_EVENT_BYTES,
                    "SSE line exceeded {MAX_SSE_EVENT_BYTES} bytes"
                );
                self.line_buf.push(b);
            }
        }
        Ok(())
    }

    fn feed_line(&mut self, line: &str) -> Result<()> {
        if line.is_empty() {
            return self.flush();
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            let add = payload.len() + usize::from(!self.event_data.is_empty());
            ensure!(
                self.event_data.len() + add <= MAX_SSE_EVENT_BYTES,
                "SSE event exceeded {MAX_SSE_EVENT_BYTES} bytes"
            );
            if !self.event_data.is_empty() {
                self.event_data.push('\n');
            }
            self.event_data.push_str(payload);
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.event_data.is_empty() {
            return Ok(());
        }
        let data = std::mem::take(&mut self.event_data);
        if data.trim() == "[DONE]" {
            self.saw_done = true;
            return Ok(());
        }
        let v: Value = serde_json::from_str(&data).context("malformed SSE JSON")?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            bail!("stream error: {err}");
        }
        let choice = v.pointer("/choices/0");
        if let Some(reason) = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(Value::as_str)
        {
            ensure!(
                !matches!(reason, "error" | "abort"),
                "stream finished with {reason}"
            );
            self.finish_signal.get_or_insert_with(Instant::now);
        }
        let delta = choice.and_then(|c| c.get("delta"));
        let has_tok = ["content", "reasoning_content", "reasoning"]
            .into_iter()
            .filter_map(|k| delta?.get(k)?.as_str())
            .any(|s| !s.is_empty());
        if has_tok {
            self.first_token.get_or_insert_with(Instant::now);
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            if let Some(c) = u.get("completion_tokens").and_then(Value::as_u64) {
                self.completion_tokens = Some(c);
            }
            if let Some(prompt) = u
                .get("prompt_tokens")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
            {
                let cached = u
                    .pointer("/prompt_tokens_details/cached_tokens")
                    .or_else(|| u.get("cached_tokens"))
                    .and_then(Value::as_u64)
                    .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX));
                self.usage = Some((prompt, cached));
            }
        }
        Ok(())
    }

    fn finish(mut self, started: Instant) -> Result<(Option<(u32, u32)>, f64)> {
        if !self.line_buf.is_empty() {
            let raw = std::mem::take(&mut self.line_buf);
            self.feed_line(&String::from_utf8_lossy(&raw))?;
        }
        self.flush()?;
        ensure!(self.saw_done, "SSE stream truncated before [DONE]");
        let first = match (self.first_token, self.completion_tokens) {
            (Some(t), _) => t,
            (None, Some(1)) => self
                .finish_signal
                .ok_or_else(|| anyhow!("stream produced no tokens"))?,
            (None, Some(n)) if n > 1 => bail!(
                "no visible token in {n} completion tokens, so the first token cannot be timed; rerun with --answer-tokens 1"
            ),
            _ => bail!("stream produced no tokens"),
        };
        Ok((self.usage, (first - started).as_secs_f64() * 1000.0))
    }
}

async fn read_error_snippet(resp: reqwest::Response) -> String {
    const LIMIT: usize = 512;
    let mut stream = resp.bytes_stream();
    let mut buf = Vec::new();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(bytes) => {
                let take = bytes.len().min(LIMIT - buf.len());
                buf.extend_from_slice(&bytes[..take]);
                if buf.len() >= LIMIT {
                    break;
                }
            }
            Err(e) => {
                let prefix = String::from_utf8_lossy(&buf);
                return format!("{} (body read error: {e})", prefix.trim());
            }
        }
    }
    String::from_utf8_lossy(&buf).trim().to_string()
}

async fn stream_prefill(
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    timeout: Duration,
) -> Result<(Option<(u32, u32)>, f64)> {
    tokio::time::timeout(timeout, async {
        let started = Instant::now();
        let resp = client.post(url).json(body).send().await.context("send")?;
        let status = resp.status();
        if !status.is_success() {
            let snippet = read_error_snippet(resp).await;
            bail!("HTTP {}: {snippet}", status.as_u16());
        }
        let (mut stream, mut sse) = (resp.bytes_stream(), SseStream::default());
        while let Some(chunk) = stream.next().await {
            sse.feed_bytes(&chunk.context("read stream")?)?;
        }
        sse.finish(started)
    })
    .await
    .map_err(|_| anyhow!("request timed out after {}s", timeout.as_secs()))?
}

pub async fn run(cfg: &CalibrateConfig, log: &mut impl Write) -> Result<FitOutput> {
    let valid = !cfg.lengths.is_empty()
        && !cfg.lengths.contains(&0)
        && cfg.repeats > 0
        && cfg.answer_tokens > 0
        && cfg.kv_capacity_tokens != Some(0);
    ensure!(
        valid,
        "positive lengths, repeats, answer_tokens, kv_capacity_tokens"
    );
    let seed = cfg.seed.unwrap_or_else(fresh_seed);
    let _ = writeln!(log, "seed={seed}");
    let timeout = Duration::from_secs(cfg.timeout_secs.max(1));
    let client = http_client(timeout)?;
    let url = format!("{}/v1/chat/completions", cfg.endpoint.trim_end_matches('/'));
    let (mut prefill, mut nonce, mut warned) = (Vec::new(), 0u64, false);
    for &len in &cfg.lengths {
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for _ in 0..cfg.repeats {
            nonce += 1;
            let prompt = unique_prompt(seed, nonce, len);
            let mut body = json!({
                "model": cfg.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": cfg.answer_tokens, "temperature": 0, "stream": true,
                "stream_options": {"include_usage": true},
            });
            if let Some(kwargs) = &cfg.chat_template_kwargs {
                body["chat_template_kwargs"] = kwargs.clone();
            }
            let (usage, ms) = stream_prefill(&client, &url, &body, timeout)
                .await
                .with_context(|| format!("prefill len={len}"))?;
            let (u, fallback) = resolve_uncached_tokens(usage, len);
            if fallback && !warned {
                warned = true;
                let _ = writeln!(log, "note: endpoint returned no usage in stream; falling back to requested prompt lengths");
            }
            xs.push(f64::from(u));
            ys.push(ms);
        }
        let (x, y) = (
            median(&xs).context("no prefill")?,
            median(&ys).context("no prefill")?,
        );
        prefill.push((x, y));
        let _ = writeln!(
            log,
            "prefill len={len} uncached={x:.0} ttft_ms={y:.2} repeats={}",
            cfg.repeats
        );
    }
    let fit = fit_calibration(&Measurements {
        prefill,
        kv_capacity_tokens: cfg.kv_capacity_tokens,
        prefill_answer_tokens: Some(cfg.answer_tokens),
        ..Default::default()
    })?;
    for note in &fit.notes {
        let _ = writeln!(log, "note: {note}");
    }
    Ok(fit)
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use clap::Parser;
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        sync::oneshot,
    };

    use super::*;
    use crate::{
        config::Config,
        engine::{Calibration, EngineParams},
        http,
    };

    #[derive(Parser, Debug)]
    struct TestCli {
        #[command(flatten)]
        cfg: CalibrateConfig,
    }

    async fn read_http_json_body(sock: &mut TcpStream) -> Option<Value> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end = loop {
            let n = sock.read(&mut tmp).await.ok()?;
            if n == 0 {
                return None;
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]);
        let content_len = headers
            .lines()
            .find_map(|line| {
                let (k, v) = line.split_once(':')?;
                k.eq_ignore_ascii_case("content-length")
                    .then(|| v.trim().parse::<usize>().ok())
                    .flatten()
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_len {
            let n = sock.read(&mut tmp).await.ok()?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
        }
        let body = buf.get(header_end..header_end + content_len)?;
        serde_json::from_slice(body).ok()
    }

    #[test]
    fn fits_recover_synthetic_table_line_and_quadratic_and_load_into_timing_model() {
        let want_table = [
            (128.0, 22.0),
            (512.0, 41.0),
            (2048.0, 95.0),
            (4096.0, 170.0),
        ];
        let (pb, pm, want_dec, cap) = (30.0, 0.015, [4.5, 24.0, -6.0], 100_000u64);
        let fit = fit_calibration(&Measurements {
            prefill: vec![want_table[3], want_table[0], want_table[2], want_table[1]],
            batched_prefill: [2048.0, 4096.0, 8192.0].map(|t| (t, pb + pm * t)).to_vec(),
            decode: [0.05, 0.25, 0.55, 0.85]
                .map(|u| (u, want_dec[0] + want_dec[1] * u + want_dec[2] * u * u))
                .to_vec(),
            kv_capacity_tokens: Some(cap),
            prefill_answer_tokens: Some(DEFAULT_ANSWER_TOKENS),
        })
        .expect("fit succeeds");
        assert!(fit.notes.is_empty(), "{:?}", fit.notes);
        assert_eq!(
            fit.json["prefill_answer_tokens"],
            json!(DEFAULT_ANSWER_TOKENS)
        );
        let cal = Calibration::from_value(&fit.json).expect("Calibration::from_value loads output");
        let mut without_meta = fit.json.clone();
        without_meta
            .as_object_mut()
            .expect("json object")
            .remove("prefill_answer_tokens");
        assert_eq!(
            Calibration::from_value(&without_meta).expect("loads without prefill_answer_tokens"),
            cal
        );
        assert_eq!(cal.kv_capacity_tokens, Some(cap));
        let TimingModel::Calibrated {
            table,
            pass_intercept_ms,
            pass_ms_per_token,
            decode,
            decode_table: None,
        } = TimingModel::fitted(&cal)
        else {
            panic!("expected Calibrated timing model");
        };
        assert_eq!(table.len(), want_table.len());
        for ((x, y), (wx, wy)) in table.iter().zip(want_table) {
            assert!((x - wx).abs() < 1e-6 && (y - wy).abs() < 1e-6);
        }
        assert!((pass_intercept_ms - pb).abs() < 1e-6 && (pass_ms_per_token - pm).abs() < 1e-9);
        for (got, want) in decode.iter().zip(want_dec) {
            assert!((got - want).abs() < 1e-6, "got {got}, want {want}");
        }
    }

    #[test]
    fn degenerate_inputs_follow_documented_fallbacks() {
        let one = fit_calibration(&Measurements {
            prefill: vec![(512.0, 40.0)],
            batched_prefill: vec![(2048.0, 75.0)],
            decode: vec![(0.2, 12.0)],
            kv_capacity_tokens: Some(4096),
            ..Default::default()
        })
        .expect("single-point fit");
        let TimingModel::Polynomial { prefill, decode } =
            TimingModel::fitted(&Calibration::from_value(&one.json).expect("loads"))
        else {
            panic!("single prefill point falls back to Polynomial");
        };
        assert_eq!(prefill, [40.0, 0.0, 0.0]);
        assert_eq!(decode, [12.0, 0.0, 0.0]);
        assert!(one.notes.iter().any(|n| n.contains("degree 0")));
        assert_eq!(
            fit_prefill_table(&[(256.0, 10.0), (256.0, 30.0), (256.0, 20.0), (128.0, 8.0)]),
            vec![[128.0, 8.0], [256.0, 20.0]]
        );
        let ([d, e, f], note) = fit_poly2(&[(0.1, 7.0), (0.5, 15.0), (0.5, 15.0)]);
        assert!((d - 5.0).abs() < 1e-9 && (e - 20.0).abs() < 1e-9 && f == 0.0 && note.is_some());
        assert_eq!(fit_poly2(&[]).0, TimingModel::POLY_DECODE);
    }

    #[test]
    fn resolve_uncached_tokens_prefers_reported_usage_and_falls_back_when_absent() {
        assert_eq!(resolve_uncached_tokens(Some((140, 16)), 128), (124, false));
        assert_eq!(resolve_uncached_tokens(Some((12, 20)), 128), (0, false));
        assert_eq!(resolve_uncached_tokens(None, 128), (128, true));
    }

    #[test]
    fn sse_parser_handles_multiline_events_partial_usage_failures_and_truncation() {
        let feed = |lines: &[&str]| -> Result<(Option<(u32, u32)>, f64)> {
            let started = Instant::now();
            let mut sse = SseStream::default();
            for line in lines {
                sse.feed_bytes(line.as_bytes())?;
            }
            sse.finish(started)
        };

        let mut sse = SseStream::default();
        sse.feed_bytes(
            b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\r",
        )
        .unwrap();
        sse.feed_bytes(b"\n\r\n").unwrap();
        assert!(sse.first_token.is_none());
        sse.feed_bytes(
            b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":90,\"cached_tokens\":10},\"error\":null}\r\r",
        )
        .unwrap();
        assert!(sse.first_token.is_none());
        assert_eq!(sse.usage, Some((90, 10)));

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\r\r",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":55}}\r\r",
            "data: [DONE]\r\r",
        ])
        .expect("bare CR event boundaries parse");
        assert_eq!(usage, Some((55, 0)));

        let p1 = unique_prompt(42, 1, 8);
        let p2 = unique_prompt(42, 2, 8);
        assert_ne!(
            &p1[..4],
            &p2[..4],
            "leading markers diverge per nonce: {p1} vs {p2}"
        );

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]\n",
            "data: }\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\n",
            "data: \"prompt_tokens\":140,\"prompt_tokens_details\":{\"cached_tokens\":16}}}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .expect("multiline SSE parses");
        assert_eq!(usage, Some((140, 16)));

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .expect("partial usage does not fail");
        assert_eq!(usage, None);

        let (usage, _) = feed(&[
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5000000000}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .expect("oversized prompt_tokens falls back");
        assert_eq!(usage, None);

        assert!(feed(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .is_ok());
        assert!(feed(&[
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n",
            "\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":0}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .is_err());
        for (reason, count) in [("stop", 2), ("length", 8)] {
            let err = feed(&[
                "data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}\n",
                "\n",
                &format!(
                    "data: {{\"choices\":[{{\"delta\":{{\"content\":\"\"}},\"finish_reason\":\"{reason}\"}}]}}\n"
                ),
                "\n",
                &format!(
                    "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":{count}}}}}\n"
                ),
                "\n",
                "data: [DONE]\n",
                "\n",
            ])
            .unwrap_err();
            assert!(
                err.to_string().contains("--answer-tokens 1")
                    && err.to_string().contains(&count.to_string()),
                "{err:#}"
            );
        }

        for reason in ["error", "abort"] {
            assert!(feed(&[
                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n",
                "\n",
                &format!(
                    "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n"
                ),
                "\n",
                "data: [DONE]\n",
                "\n",
            ])
            .is_err());
        }

        let token = "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n";
        let err = feed(&[
            token,
            "\n",
            "data: {\"error\":{\"message\":\"boom\"}}\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .unwrap_err();
        assert!(err.to_string().contains("stream error"), "{err:#}");
        let err = feed(&[
            token,
            "\n",
            "data: {not-json\n",
            "\n",
            "data: [DONE]\n",
            "\n",
        ])
        .unwrap_err();
        assert!(err.to_string().contains("malformed SSE JSON"), "{err:#}");
        assert!(feed(&[token, "\n"]).is_err());
    }

    #[tokio::test]
    async fn driver_round_trips_against_in_process_realistic_http_worker() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let worker_timing = TimingModel::fitted(
            &Calibration::from_value(&json!({
                "prefill_table_ms": [[32, 10], [256, 130], [1024, 250]],
                "prefill_pass_ms": {"intercept_ms": 10.0, "ms_per_token": 0.25},
                "decode_ms": [1.0, 0.0, 0.0],
            }))
            .expect("valid worker calibration"),
        );
        let worker_cfg = Arc::new(Config {
            realistic: true,
            engine: EngineParams {
                timing: worker_timing,
                kv_capacity_tokens: 4096,
                ..EngineParams::default()
            },
            ..Config::default()
        });
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let server = http::serve_with_listener_until(worker_cfg, listener, async {
            let _ = stop_rx.await;
        });
        let cfg = CalibrateConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            model: "mock-model".into(),
            lengths: vec![32, 256, 1024],
            repeats: 3,
            answer_tokens: DEFAULT_ANSWER_TOKENS,
            kv_capacity_tokens: Some(4096),
            timeout_secs: 30,
            chat_template_kwargs: None,
            seed: None,
        };
        let (mut log1, mut log2) = (Vec::new(), Vec::new());
        let ((), (fit1, fit2)) = tokio::join!(server, async {
            let r1 = run(&cfg, &mut log1).await;
            let r2 = run(&cfg, &mut log2).await;
            let _ = stop_tx.send(());
            (r1, r2)
        });
        let log_text = String::from_utf8(log1).expect("utf8 log");
        assert!(
            log_text
                .matches("falling back to requested prompt lengths")
                .count()
                <= 1,
            "fallback warning printed at most once: {log_text}"
        );
        let dir = tempfile::tempdir().expect("tempdir");
        for (i, fit) in [fit1, fit2].into_iter().enumerate() {
            let fit = fit.expect("sweep");
            assert_eq!(
                fit.json["prefill_answer_tokens"],
                json!(DEFAULT_ANSWER_TOKENS)
            );
            let path = dir.path().join(format!("cal{i}.json"));
            std::fs::write(&path, serde_json::to_string_pretty(&fit.json).unwrap()).unwrap();
            let cal =
                Calibration::load(path.to_str().unwrap()).expect("Calibration::load succeeds");
            let TimingModel::Calibrated { table, .. } = TimingModel::fitted(&cal) else {
                panic!("expected Calibrated");
            };
            assert_eq!(table.len(), 3, "{table:?}");
            assert_eq!((table[0].0, table[1].0, table[2].0), (32.0, 256.0, 1024.0));
            assert!(
                table[0].1 < table[1].1 && table[1].1 < table[2].1,
                "run {i} TTFT grows with length even on warm cache: {table:?}"
            );
            assert_eq!(cal.kv_capacity_tokens, Some(4096));
        }
    }

    #[tokio::test]
    async fn no_usage_stream_warns_once_per_sweep_and_uses_requested_lengths() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        let server = async move {
            loop {
                let (mut sock, _) = tokio::select! {
                    _ = &mut stop_rx => break,
                    accepted = listener.accept() => accepted.expect("accept"),
                };
                let mut req = [0u8; 4096];
                let _ = sock.read(&mut req).await;
                let sse =
                    "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        };
        let cfg = CalibrateConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            model: "m".into(),
            lengths: vec![16, 64],
            repeats: 2,
            answer_tokens: DEFAULT_ANSWER_TOKENS,
            kv_capacity_tokens: None,
            timeout_secs: 10,
            chat_template_kwargs: None,
            seed: None,
        };
        let mut log = Vec::new();
        let ((), fit) = tokio::join!(server, async {
            let res = run(&cfg, &mut log).await;
            let _ = stop_tx.send(());
            res
        });
        let fit = fit.expect("no-usage sweep succeeds");
        let log_text = String::from_utf8(log).expect("utf8");
        assert_eq!(
            log_text
                .matches("falling back to requested prompt lengths")
                .count(),
            1,
            "expected exactly one fallback note: {log_text}"
        );
        let cal = Calibration::from_value(&fit.json).expect("loads");
        let TimingModel::Calibrated { table, .. } = TimingModel::fitted(&cal) else {
            panic!("expected Calibrated");
        };
        assert_eq!((table[0].0, table[1].0), (16.0, 64.0));
    }

    fn prompt_word_count(body: &Value) -> usize {
        body.pointer("/messages/0/content")
            .and_then(Value::as_str)
            .map_or(0, |s| s.split_whitespace().count())
    }

    fn sse_parts(count: u64, finish_reason: &str, usage: &str) -> (String, String) {
        let first = "data: {\"choices\":[{\"delta\":{\"content\":\"t0\"}}]}\n\n".to_string();
        let mut rest = String::new();
        for i in 1..count {
            rest.push_str(&format!(
                "data: {{\"choices\":[{{\"delta\":{{\"content\":\"t{i}\"}}}}]}}\n\n"
            ));
        }
        rest.push_str(&format!(
            "data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\n\
             data: {{\"choices\":[],\"usage\":{usage}}}\n\n\
             data: [DONE]\n\n"
        ));
        (first, rest)
    }

    async fn serve_sse_stub<F>(
        listener: TcpListener,
        mut stop_rx: oneshot::Receiver<()>,
        mut reply: F,
    ) where
        F: FnMut(&Value) -> (String, String, Duration, Duration),
    {
        loop {
            let (mut sock, _) = tokio::select! {
                _ = &mut stop_rx => break,
                accepted = listener.accept() => accepted.expect("accept"),
            };
            let _ = sock.set_nodelay(true);
            let body = read_http_json_body(&mut sock).await.expect("json body");
            let (first, rest, before_first, before_rest) = reply(&body);
            let headers = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                first.len() + rest.len()
            );
            let _ = sock.write_all(headers.as_bytes()).await;
            if !before_first.is_zero() {
                tokio::time::sleep(before_first).await;
            }
            let _ = sock.write_all(first.as_bytes()).await;
            let _ = sock.flush().await;
            if !before_rest.is_zero() {
                tokio::time::sleep(before_rest).await;
            }
            let _ = sock.write_all(rest.as_bytes()).await;
            let _ = sock.flush().await;
        }
    }

    async fn run_with_sse_stub<F, C, Fut, T>(reply: F, client: C) -> T
    where
        F: FnMut(&Value) -> (String, String, Duration, Duration),
        C: FnOnce(u16) -> Fut,
        Fut: std::future::Future<Output = T>,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let ((), out) = tokio::join!(serve_sse_stub(listener, stop_rx, reply), async {
            let res = client(port).await;
            let _ = stop_tx.send(());
            res
        });
        out
    }

    fn parse_cli(endpoint: &str, extra: &[&str]) -> Result<CalibrateConfig, clap::Error> {
        let mut argv = vec!["calibrate", "--endpoint", endpoint];
        argv.extend_from_slice(extra);
        TestCli::try_parse_from(argv).map(|cli| cli.cfg)
    }

    fn stub_cfg(
        port: u16,
        lengths: Vec<usize>,
        repeats: usize,
        answer_tokens: u32,
    ) -> CalibrateConfig {
        CalibrateConfig {
            endpoint: format!("http://127.0.0.1:{port}"),
            model: "m".into(),
            lengths,
            repeats,
            answer_tokens,
            kv_capacity_tokens: None,
            timeout_secs: 15,
            chat_template_kwargs: None,
            seed: Some(7),
        }
    }

    fn calibrated_table(fit: FitOutput) -> Vec<(f64, f64)> {
        let cal = Calibration::from_value(&fit.json).expect("loads");
        let TimingModel::Calibrated { table, .. } = TimingModel::fitted(&cal) else {
            panic!("expected Calibrated");
        };
        table
    }

    #[tokio::test]
    async fn answer_tokens_flag_defaults_to_eight_accepts_one_and_refuses_zero() {
        let mut cfg = parse_cli("http://127.0.0.1:1", &[]).expect("default parses");
        assert_eq!(cfg.answer_tokens, 8);
        assert_eq!(
            parse_cli("http://127.0.0.1:1", &["--answer-tokens", "1"])
                .expect("1 parses")
                .answer_tokens,
            1
        );
        let zero_err = parse_cli("http://127.0.0.1:1", &["--answer-tokens", "0"])
            .unwrap_err()
            .to_string();
        assert!(
            zero_err.contains("answer-tokens") && zero_err.contains('1'),
            "unexpected error for --answer-tokens 0: {zero_err}"
        );
        cfg.answer_tokens = 0;
        let run_err = run(&cfg, &mut Vec::new()).await.unwrap_err().to_string();
        assert!(
            run_err.contains("answer_tokens"),
            "run() should refuse answer_tokens=0: {run_err}"
        );
    }

    #[tokio::test]
    async fn sweep_sends_requested_answer_tokens_and_records_in_output() {
        let seen = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
        let seen_srv = Arc::clone(&seen);
        let (fit_default, fit_explicit) = run_with_sse_stub(
            move |body| {
                let asked = body.get("max_tokens").and_then(Value::as_u64);
                seen_srv.lock().expect("lock").push(asked);
                let prompt_tokens = prompt_word_count(body) + 12;
                let count = asked.unwrap_or(1).max(1);
                let usage = format!(
                    "{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{count},\"prompt_tokens_details\":{{\"cached_tokens\":4}}}}"
                );
                let (first, rest) = sse_parts(count, "length", &usage);
                (first, rest, Duration::ZERO, Duration::ZERO)
            },
            |port| async move {
                let endpoint = format!("http://127.0.0.1:{port}");
                let default_cfg =
                    parse_cli(&endpoint, &["--lengths", "16,48", "--repeats", "2"]).expect("cli");
                let explicit_cfg = parse_cli(
                    &endpoint,
                    &["--lengths", "16,48", "--repeats", "2", "--answer-tokens", "3"],
                )
                .expect("cli");
                (
                    run(&default_cfg, &mut Vec::new()).await,
                    run(&explicit_cfg, &mut Vec::new()).await,
                )
            },
        )
        .await;
        let (fit_default, fit_explicit) = (
            fit_default.expect("default"),
            fit_explicit.expect("explicit"),
        );
        assert_eq!(fit_default.json["prefill_answer_tokens"], json!(8));
        assert_eq!(fit_explicit.json["prefill_answer_tokens"], json!(3));
        assert_eq!(
            *seen.lock().expect("lock"),
            [Some(8); 4]
                .into_iter()
                .chain([Some(3); 4])
                .collect::<Vec<_>>()
        );
        let table = calibrated_table(fit_default);
        assert_eq!((table[0].0, table[1].0), (24.0, 56.0));
    }

    #[tokio::test]
    async fn one_token_first_token_delay_appears_only_when_answer_tokens_is_one() {
        const ONE_TOKEN_DELAY: Duration = Duration::from_millis(300);
        const LATER_TOKENS_DELAY: Duration = ONE_TOKEN_DELAY;

        let (fit_default, fit_one) = run_with_sse_stub(
            |body| {
                let asked = body
                    .get("max_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(1)
                    .max(1);
                let words = prompt_word_count(body);
                let usage = format!("{{\"prompt_tokens\":{words},\"completion_tokens\":{asked}}}");
                let (first, rest) = sse_parts(asked, "length", &usage);
                let before_first = if asked == 1 {
                    ONE_TOKEN_DELAY
                } else {
                    Duration::ZERO
                };
                let before_rest = if asked > 1 {
                    LATER_TOKENS_DELAY
                } else {
                    Duration::ZERO
                };
                (first, rest, before_first, before_rest)
            },
            |port| async move {
                let default_cfg = stub_cfg(port, vec![32, 128], 3, DEFAULT_ANSWER_TOKENS);
                let one_cfg = stub_cfg(port, vec![32, 128], 3, 1);
                (
                    run(&default_cfg, &mut Vec::new()).await,
                    run(&one_cfg, &mut Vec::new()).await,
                )
            },
        )
        .await;
        let t_def = calibrated_table(fit_default.expect("default sweep"));
        let t_one = calibrated_table(fit_one.expect("1-token sweep"));
        assert_eq!(t_def.len(), 2);
        assert_eq!(t_one.len(), 2);
        for (&(x_def, y_def), &(x_one, y_one)) in t_def.iter().zip(&t_one) {
            assert_eq!(x_def, x_one);
            assert!(
                y_one >= 250.0,
                "1-token sweep missed 300ms delay at x={x_one}: {y_one:.1}ms"
            );
            assert!(
                y_def < 150.0,
                "default sweep TTFT too high at x={x_def}: {y_def:.1}ms (1-token delay hit, or a later token timed)"
            );
            assert!(
                y_one - y_def >= 150.0,
                "1-token delay gap too small at x={x_def}: one={y_one:.1}ms default={y_def:.1}ms"
            );
        }
    }

    #[tokio::test]
    async fn early_eos_before_answer_tokens_keeps_first_token_time_and_point() {
        let started = Instant::now();
        let mut sse = SseStream::default();
        let (first_evt, rest_evts) =
            sse_parts(2, "stop", "{\"prompt_tokens\":80,\"completion_tokens\":2}");
        sse.feed_bytes(first_evt.as_bytes()).unwrap();
        let first = sse.first_token.expect("first token stamped");
        sse.feed_bytes(rest_evts.as_bytes()).unwrap();
        assert_eq!(sse.first_token, Some(first));
        assert_eq!(
            sse.finish(started).expect("early EOS succeeds").0,
            Some((80, 0))
        );

        let seen = Arc::new(Mutex::new(Vec::<Option<u64>>::new()));
        let seen_srv = Arc::clone(&seen);
        let fit = run_with_sse_stub(
            move |body| {
                seen_srv
                    .lock()
                    .expect("lock")
                    .push(body.get("max_tokens").and_then(Value::as_u64));
                let (first, rest) =
                    sse_parts(2, "stop", "{\"prompt_tokens\":96,\"completion_tokens\":2}");
                (first, rest, Duration::ZERO, Duration::ZERO)
            },
            |port| async move {
                let cfg = stub_cfg(port, vec![32], 2, DEFAULT_ANSWER_TOKENS);
                run(&cfg, &mut Vec::new()).await
            },
        )
        .await
        .expect("early-EOS sweep succeeds");
        assert_eq!(*seen.lock().expect("lock"), vec![Some(8), Some(8)]);
        assert_eq!(fit.json["prefill_table_ms"][0][0], json!(96.0));
    }
}
