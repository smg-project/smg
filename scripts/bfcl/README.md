# BFCL nightly A/B — `scripts/bfcl/`

**Track B** of the parser-verification proposal: run the **official** Berkeley Function Calling Leaderboard (`bfcl-eval`) against two serving "arms" and diff the scores. The companion **Track A** (an offline, deterministic parser-conformance gate) is proposed but not yet built.

## The experiment

Two arms expose an identical OpenAI `/v1` endpoint. The same official `bfcl` CLI (FC mode) is pointed at each; **everything is held fixed except the frontend**, so any score delta is attributable to the tokenization + parsing layer — the number that argues for an engine adopting SMG's frontend.

| | baseline | candidate |
|---|---|---|
| arm | **pure vLLM** | **SMG → vLLM (gRPC)** |
| who renders the chat template + tokenizes | vLLM | SMG |
| who parses tool calls / reasoning | vLLM (`--tool-call-parser hermes`) | SMG (`--tool-call-parser qwen3`) |
| model · engine · checkpoint · sampling | **identical** | **identical** |

**Why FC mode is mandatory.** BFCL's `…-FC` model handlers send the native `tools` param and score `response.choices[].message.tool_calls` — i.e. the *server's parsed output*. The non-FC (prompt) handlers format tools into the prompt and parse the text themselves, bypassing the server parser. Only FC mode puts SMG's / vLLM's parser on the critical path, so the driver always uses the `-FC` handler (e.g. `Qwen/Qwen3-4B-Instruct-2507-FC`).

## Files

| file | what |
|---|---|
| `launch_arm.sh` | bring up one arm (`a` = pure vLLM, `b` = vLLM-gRPC + SMG); prints its base_url; `stop` tears down via pidfiles. Fully env-parameterised. |
| `run_ab.py` | point official `bfcl generate`+`evaluate` (FC mode) at both arms, parse per-category accuracy + test-case count, emit a markdown + JSON comparison table (with both **unweighted** = mean-of-categories and **weighted-by-n** = micro overall, matching BFCL's `calculate_unweighted/weighted_accuracy`), and a regression gate. Arms must already be serving. |
| `register_bfcl_model.py` | register a model that bfcl-eval doesn't ship a handler for yet (new SKUs), by cloning an existing FC entry. Idempotent. |

## Quick start (manual, e.g. on a GPU box)

```bash
# 0) one-time: a venv with bfcl-eval (+ soundfile), and ninja in the *vLLM* env
#    for torch.compile / CUDA-graph kernel builds (see Gotchas).
python -m venv ~/bfcl-env && ~/bfcl-env/bin/pip install bfcl-eval soundfile
~/vllm-env/bin/pip install ninja          # then ensure ~/vllm-env/bin is on PATH

# teach bfcl about a model it doesn't ship a handler for yet (new SKUs)
~/bfcl-env/bin/python register_bfcl_model.py --model-id Qwen/Qwen3.8-27B

# 1) bring up both arms (here: Qwen3.8-27B, TP=2, one arm per GPU pair)
export BFCL_MODEL=Qwen/Qwen3.8-27B VLLM_BIN=~/vllm-env/bin/vllm \
       VLLM_PYTHON=~/vllm-env/bin/python SMG_LAUNCH="$HOME/smg/target/ci/smg launch" \
       BFCL_TP=2 BFCL_MAX_MODEL_LEN=16384 PATH=~/vllm-env/bin:$PATH
A_URL=$(BFCL_GPU=0,1 BFCL_VLLM_TOOL_PARSER=qwen3_xml BFCL_VLLM_REASONING_PARSER=qwen3 bash launch_arm.sh a)
B_URL=$(BFCL_GPU=2,3 BFCL_SMG_TOOL_PARSER=qwen3_tagged bash launch_arm.sh b)

# 2) run the official A/B
~/bfcl-env/bin/python run_ab.py \
    --baseline  "vllm=$A_URL" \
    --candidate "smg=$B_URL" \
    --bfcl-model Qwen/Qwen3.8-27B-FC \
    --categories simple_python,multiple,parallel,irrelevance \
    --bfcl ~/bfcl-env/bin/bfcl --project-root ~/bfcl_ab \
    --out ~/bfcl_ab.md --json-out ~/bfcl_ab.json

# 3) teardown
bash launch_arm.sh stop
```

Key env knobs for `launch_arm.sh`: `BFCL_GPU` (CUDA_VISIBLE_DEVICES, e.g. `0,1`), `BFCL_TP` (tensor-parallel size — match the GPU count), `BFCL_MAX_MODEL_LEN`, `BFCL_{VLLM,SMG}_{TOOL,REASONING}_PARSER`, `BFCL_VLLM_EXTRA` for extra vLLM flags, and `BFCL_VLLM_ENV` for extra vLLM environment (`NAME=VALUE` words).

`run_ab.py` exits non-zero if the candidate's overall accuracy drops more than `--tolerance` (default 2pp) below the baseline.

## Per-model parser flags (the weekly matrix)

The manual workflow accepts `reasoning_parser` for both servers. Set `smg_reasoning_parser` as well when the Symphony table name differs from vLLM’s parser name.

| model (matrix leg) | runner | TP/arm | pure-vLLM `--tool-call-parser` / `--reasoning-parser` | SMG `--tool-call-parser` / `--reasoning-parser` |
|---|---|---|---|---|
| Qwen3.8-27B (`qwen3.8`) | `4-gpu-h100` | 2 | `qwen3_xml` / `qwen3` | `qwen3_tagged` / — |
| gpt-oss-120b (`gpt-oss`) | `4-gpu-h100` | 2 | `openai` / — | _(none — SMG auto-routes harmony)_ / — |
| DeepSeek-V4.1-Flash-1214 (`deepseek-v4.1`) | `blackwell` | 8 (seq) | `deepseek_v41` / `deepseek_v41` (+`--tokenizer-mode deepseek_v41 --trust-remote-code`; vLLM 0.35.0 wheel) | `deepseek_v4.1` / — |
| MiniMax-M3 MXFP8 (`minimax-m3`) | `blackwell` | 4 | `minimax_m3` / `minimax_m3` (+`--trust-remote-code --block-size 128 --attention_config.indexer_kv_dtype fp8`) | `minimax_m3` / `minimax_m3` |
| GLM-5.3-Flash (`glm-5.3-flash`) | `blackwell` | 4 | `glm47` / `glm45` (+`--trust-remote-code --kv-cache-dtype fp8`; per-commit vLLM main wheel) | `glm` / — |
| DeepSeek-V4.1-Flash-1214 (`deepseek-v4.1-amd`) | `mi300x` | 4 | `deepseek_v41` / `deepseek_v41` (+`--tokenizer-mode deepseek_v41 --trust-remote-code --moe-backend aiter --engram-config {"cpu_offload":true} --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}`; vLLM 0.35.0 ROCm image) | `deepseek_v4.1` / — |
| MiniMax-M3 MXFP8 (`minimax-m3-amd`) | `mi300x` | 8 (seq) | `minimax_m3` / `minimax_m3` (+`--trust-remote-code --block-size 128 --attention-backend TRITON_ATTN --language-model-only --async-scheduling --max-num-batched-tokens 16384`; vLLM ROCm nightly image) | `minimax_m3` / `minimax_m3` |
| GLM-5.3-Flash (`glm-5.3-flash-amd`) | `mi300x` | 4 | `glm47` / `glm45` (+`--trust-remote-code --attention-backend ROCM_AITER_MLA_SPARSE --max-num-seqs 512`; vLLM ROCm nightly image) | `glm` / — |

> **gpt-oss needs no SMG tool-call-parser.** SMG reads gpt-oss with its `gpt_oss`
> table (`crates/symphony/src/formats/gpt_oss.rs`), selected by the model card: a
> `gpt-oss` model id / `GptOssForCausalLM` architecture. So
> the SMG arm passes **no** `--tool-call-parser` (`BFCL_SMG_TOOL_PARSER=""`). The
> `—` in **both** reasoning-parser columns for gpt-oss is likewise intentional:
> harmony carries its own reasoning channel, so neither arm sets a reasoning parser.
>
> The mid-2026 SKU ids and a couple of vLLM parser names may shift; confirm against
> the installed vLLM build: `vllm serve --help | grep -A40 tool-call-parser`.

## Matrix & runners

The weekly run (`.github/workflows/nightly-bfcl.yml`, Mondays 07:17 UTC) runs the A/B as
a GitHub Actions matrix — one leg per model, `fail-fast: false`, each on its own runner:

- `4-gpu-h100` — Qwen3.8-27B and gpt-oss-120b, TP=2 per arm (GPUs 0,1 + 2,3).
- `blackwell` (B200) — MiniMax-M3 MXFP8 and GLM-5.3-Flash, TP=4 per arm (GPUs 0-3 +
  4-7); DeepSeek-V4.1-Flash needs the whole node (TP=8, arms sequential). The
  scheduled run skips these legs while the `blackwell` runner is offline (it has
  served no job since 2026-09-18); a `workflow_dispatch`, with or without `only`,
  still runs them.
- `mi300x` (AMD Instinct MI300X; label overridable with the repo variable
  `SMG_RUNNER_AMD_GPU`, falling back to `SMG_RUNNER_AMD_GPU_8`) — `gpt-oss-amd` and `qwen3.8-amd`: the H100 legs'
  models and parsers, TP=1 per arm, both arms concurrent on GPUs 0 and 1. The
  legs run in vLLM's ROCm image, held at `vllm/vllm-openai-rocm:v0.31.0` (set up
  by `scripts/ci_setup_vllm_rocm_image.sh`) while the H100 legs run the CUDA pin
  in `scripts/ci_install_vllm.sh`, so an AMD leg and its H100 counterpart differ
  in hardware and in vLLM release. The runner needs only Docker and the GPUs, not
  a particular ROCm release. These legs need an AMD-provided self-hosted runner
  and `SMG_RUN_AMD_BFCL=true`, including explicit `workflow_dispatch` requests.
  With that gate enabled, `SMG_RUN_AMD_LEGS=true` selects AMD automatically;
  otherwise a dispatch must ask for it with `only` or `hardware: amd`.
  They never run on `pull_request`. Keep the BFCL gate off until shared-host
  admission and process-owned teardown are qualified: the container-local BFCL
  lock does not provide cross-CI exclusion.

  The AMD legs whose models need ROCm fixes newer than v0.31.0 run in a newer
  pinned vLLM ROCm image instead (a nightly on the channel the model's vLLM recipe
  names, or vLLM 0.35.0 for DeepSeek-V4.1-Flash-1214), with the flags and engine
  environment (`vllm_env`) of the configuration that recipe marks verified on MI300X:
  - `deepseek-v4.1-amd` — DeepSeek-V4.1-Flash, TP=4 per arm with the Engram
    tables in host memory, both arms concurrent (GPUs 0-3 + 4-7).
  - `minimax-m3-amd` — MiniMax-M3 MXFP8 on the whole node (TP=8, arms
    sequential).
  - `glm-5.3-flash-amd` — GLM-5.3-Flash, TP=4 per arm, both arms concurrent
    (GPUs 0-3 + 4-7). The recipe marks MI355X verified but not MI300X, so this
    leg follows its generic AMD settings.

All legs use `max_model_len` **32768**: the `multi_turn` categories emit ~18k-token
prompts that 400'd ("decoder prompt longer than the maximum model length") at 16384.
Weights already fit at each leg's TP and the extra KV for a 32k window is only a few
GB/sequence, so the larger context needs no extra GPUs — arms stay **concurrent**.

Each leg sets `arm_mode`:

- **concurrent** (the half-node legs) — both arms serve at once on opposite GPU halves;
  `run_ab.py` scores them **in parallel** (separate servers/GPUs, no contention) and diffs.
- **sequential** (`deepseek-v4.1`, `minimax-m3-amd`) — for a model that needs the whole node (TP=8)
  so the arms can't coexist: `run_ab.py --score-arm` scores arm A alone → tears it
  down → scores arm B alone → `--diff-baseline/--diff-candidate` compares the two
  saved score files. Flip a leg's `arm_mode` to enable it.

Per the A/B's premise, model size is irrelevant — a smaller same-family checkpoint
exercises the identical parser — so the matrix uses DeepSeek-V4.1-Flash to validate
the `deepseek_v41` parser without the full V4.1 weights. There is no Kimi leg: the
former Kimi-K2.6 leg exercised the K2 parser, not the K3 one SMG now ships, and every
published Kimi-K3 checkpoint is about 1.5 TB, which does not fit a single 8-GPU node.

`workflow_dispatch` can target one leg via the `only` input, or one vendor's legs
via `hardware` (`both`, the default, `nvidia` or `amd`), and override
`model`/`bfcl_model`/parsers per run. PRs touching this pipeline run the H100 and
Blackwell legs as an end-to-end sanity check, but cheaply — the PR category set
is a tiny non-live subset (`simple_python,irrelevance`) for every leg.

A leg whose model the pinned vLLM release (`scripts/ci_install_vllm.sh`) cannot serve
sets `vllm_commit` + `vllm_version` in its matrix entry; the job then swaps in that
per-commit main wheel from `wheels.vllm.ai/<commit>` for **both** arms (the A/B stays
engine-identical). `deepseek-v4.1` takes vLLM 0.35.0's wheel, the first release whose
encoder matches the 1214 checkpoint's, and `glm-5.3-flash` a main wheel; drop a leg's
keys once the CI pin carries what it needs. While a leg has keys it runs their
wheel, not the pin, unless its `vllm_version` is the pin, as `deepseek-v4.1`'s 0.35.0
now is: its keys can go after its next clean run. The AMD legs
cannot take these wheels (they are CUDA builds); an AMD leg sets its own `image` instead.

## Gotchas discovered while bringing this up (read before debugging)

- **`bfcl-eval` needs `soundfile`.** Its Qwen handler imports `qwen_agent` → `soundfile`; without it `bfcl --help` itself crashes. `pip install soundfile`.
- **Cap the context.** Qwen3-4B defaults to a 256K `max_model_len` → ~36 GiB KV cache → engine init OOM. Pass `--max-model-len 16384` (the launch helper defaults to this); use the **same** value on both arms.
- **Install `ninja` in the vLLM env (do NOT reach for `--enforce-eager`).** vLLM's torch.compile / CUDA-graph path shells out to `ninja` to build kernels (required for newer archs like Qwen3.6's `qwen3_5`); if it's missing the engine dies with `No such file or directory: 'ninja'`. `--enforce-eager` only *hides* this by skipping compilation (slower). Real fix: `pip install ninja` in the vLLM env **and put its bin on `PATH`** (vLLM execs `ninja` by name) — then run with CUDA graphs, no `--enforce-eager`.
- **Don't force HF offline.** With the model cached, bfcl runs fine online (~7 req/s measured); a one-off slow run is usually a transient HF hiccup, not a systematic per-request throttle. `run_ab.py` does **not** set `HF_HUB_OFFLINE`; set it yourself only for air-gapped boxes. No HF token is needed for public models.
- **New models need a bfcl handler.** bfcl-eval pins a fixed model list; a brand-new SKU (e.g. `Qwen/Qwen3.6-27B`) isn't in it, so `bfcl generate --model <id>-FC` fails with "Unknown model_name". Run `register_bfcl_model.py --model-id <id>` first — it registers the id with **`OpenAICompletionsHandler`** (generic OpenAI Chat Completions FC: native `tools`, server-parsed `tool_calls`, OpenAI-message multi-turn). Do **not** use the model-family *local* handlers (e.g. `QwenFCHandler`): they re-serialize multi-turn tool calls into a text prompt assuming a `{"name","arguments"}` shape and `KeyError` on SKUs whose tool-call JSON differs (DeepSeek-V4 → `'arguments'`, MiniMax-M2 → `'name'`). `run_ab.py` points bfcl at each arm via `OPENAI_BASE_URL`.
- **Qwen tagged calls.** Registered Qwen3.6 checkpoints use the tagged-call table. For a checkpoint served under a custom name, set `--tool-call-parser qwen3_tagged` explicitly.
- **Use the `-FC` handler.** `Qwen/Qwen3-4B-Instruct-2507-FC`, not the bare name (which is prompt mode and bypasses the server parser).
- **`bfcl generate --skip-server-setup`** points at `LOCAL_SERVER_ENDPOINT` / `LOCAL_SERVER_PORT`. (Custom full base_urls behind a proxy are still rigid — gorilla issue #1280.)
- **`EngineDeadError` on startup is usually the missing-`ninja` issue above** (the engine dies around CUDA-graph capture / first compile). Install `ninja` and put it on `PATH` rather than falling back to `--enforce-eager`.

## Validation status — ran end-to-end ✅

Run on a dev H100 box, **`Qwen/Qwen3.6-27B` at TP=2** (one arm per GPU pair), the **full `non_live` set** (1390 cases), FC mode, temp 0.001 — **no `--enforce-eager`, online HF** (the clean config, after `pip install ninja`):

| category | pure vLLM (`qwen3_xml`) | SMG → vLLM gRPC (`qwen_xml`) | Δ |
|---|---|---|---|
| simple_python | 95.00 | 94.75 | −0.25 |
| simple_java | 64.00 | 64.00 | 0.00 |
| simple_javascript | 72.00 | 72.00 | 0.00 |
| multiple | 91.00 | 91.50 | +0.50 |
| parallel | 89.50 | 90.00 | +0.50 |
| parallel_multiple | 91.00 | 91.50 | +0.50 |
| irrelevance | 84.58 | 84.58 | 0.00 |
| **overall (unweighted)** | **83.87** | **84.05** | **+0.18** |

So SMG's Rust frontend is **at parity** with vLLM's native parser across the full non-live set — marginally ahead overall (+0.18pp), and never worse than −0.25pp on any category. Both arms reasoning-parse `<think>` into `reasoning_content` and emit native `tool_calls` (FC confirmed end to end). The low java/js numbers are the *model's* non-Python ability (identical on both arms) — confirming the A/B isolates the frontend, not model quality. (An earlier `simple_python`-only run on Qwen3-4B gave 95.50 vs 95.25, same parity story.)

Scope note: the table above is the `non_live` slice. The **nightly** runs the broader reproducible set — **`non_live` + `live` + `multi_turn`** (17 categories; `live` is real-user data, `multi_turn` is state-based simulation — both static, no internet). It excludes the agentic/executable categories (`web_search_*`, `memory_*`, `exec_*`) that need web-search/memory/sandbox infra. **PRs** that touch the pipeline run only a quick non-live sanity subset (`simple_python,irrelevance`); per-PR correctness is the job of the Track-A parser-conformance gate, which is proposed but not yet built. Scale to multiple runs × the five target models for tight confidence intervals.
