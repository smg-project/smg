#!/usr/bin/env python3
"""Two cell groups that `run.py run` does not start: concurrency and chat templates.

    ext.py threads --corpus DIR [--families a,b] [--columns a,b] [--threads 1,2,4] [--rounds 3]
    ext.py chat --corpus DIR [--families a,b] [--rounds 3]

Both read the binaries and model files `run.py prepare` left under --output and --models, and
append one JSON line per process to `--output/raw/threads.jsonl` and `--output/raw/chat.jsonl`
in the form `run.py run` writes (`{"ctx": ..., "out": ...}`).

threads: the `threads` cell of cells.rs. N threads of one process encode the texts of a size class
on one shared tokenizer, every thread 30 timed encodes of its own texts (cold) behind 3 warm-ups;
the process is not pinned, so N threads take N cores. The line holds the aggregate tokens per second
over the wall time and the per-encode latency percentiles. With more threads than cores the cell
shows what a shared tokenizer does under oversubscription, not a speed-up.

chat: `smg chat` (the adapter's chat-template cell) and `chat_ref.py` (Transformers'
`apply_chat_template`) on the conversations of `chat_cases.py`, pinned to one core. The cell also
writes both sides' rendered prompts and ids, and the record says whether they are equal.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import run as harness

HERE = Path(__file__).resolve().parent


def threads(args):
    sink = harness.Sink(args.output / "raw" / "threads.jsonl")
    first = 1 + max((r["ctx"]["round"] for r in harness.records(sink.path)), default=0)
    counts = [int(n) for n in args.threads.split(",")]
    for number in range(first, first + args.rounds):
        for family in harness.families_of(args):
            directory = str(args.models / family)
            shift = 0
            for cls in args.classes.split(","):
                for count in counts:
                    cell = ["threads", directory, str(args.corpus / "perf"), "--class", cls]
                    cell += [
                        "--mode",
                        "cold",
                        "--threads",
                        str(count),
                        "--reps",
                        "30",
                        "--warm",
                        "3",
                    ]
                    harness.cell(args, sink, family, "", shift, lambda _, a=cell: a, round=number)
                    shift += 1


def lines_of(text):
    out = {}
    for line in text.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("cell") == "chat":
            out[value["case"]] = value
    return out


def chat(args):
    sink = harness.Sink(args.output / "raw" / "chat.jsonl")
    first = 1 + max((r["ctx"]["round"] for r in harness.records(sink.path)), default=0)
    cases = args.corpus / "chat.jsonl"
    scratch = args.output / "chat"
    scratch.mkdir(parents=True, exist_ok=True)
    for number in range(first, first + args.rounds):
        for family in harness.families_of(args):
            directory = str(args.models / family)
            sides = {
                "smg": [str(args.output / "bin" / "smg"), "chat", directory, str(cases)],
                "transformers": [sys.executable, str(HERE / "chat_ref.py"), directory, str(cases)],
            }
            found, rendered = {}, {}
            for column, command in sides.items():
                out = scratch / f"{family}.{column}.jsonl"
                out.unlink(missing_ok=True)
                command = ["taskset", "-c", args.core, *command, "--reps", str(args.reps)]
                command += ["--warm", "20", "--out", str(out)]
                done = subprocess.run(
                    command, capture_output=True, encoding="utf-8", errors="replace"
                )
                found[column] = (done.returncode, lines_of(done.stdout), done.stderr[-300:])
                rendered[column] = {r["name"]: r for r in harness.records(out)}
            for column, (rc, by_case, stderr) in found.items():
                if not by_case:
                    context = {"column": column, "family": family, "rc": rc, "stderr": stderr}
                    sink.write({"ctx": context, "out": None}, round=number)
                for case, line in by_case.items():
                    ours, theirs = rendered["smg"].get(case), rendered["transformers"].get(case)
                    both = ours is not None and theirs is not None
                    context = {
                        "stamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "column": column,
                        "family": family,
                        "cores": args.core,
                        "rc": rc,
                        "same_text": both and ours["text"] == theirs["text"],
                        "same_ids": both and ours["ids"] == theirs["ids"],
                    }
                    sink.write({"ctx": context, "out": line}, round=number)
            print(family, {c: (v[0], len(v[1])) for c, v in found.items()}, flush=True)


def main():
    def names(text):
        return [name for name in text.split(",") if name]

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["threads", "chat"])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("/tmp/smg-tokenizer-models"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/smg-compare-results"))
    parser.add_argument("--columns", type=names, default=[])
    parser.add_argument("--families", type=names, default=[])
    parser.add_argument("--threads", default="1,2,4")
    parser.add_argument("--classes", default="2k")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--core", default="1", help="chat: the core both sides are pinned to")
    args = parser.parse_args()
    {"threads": threads, "chat": chat}[args.action](args)


if __name__ == "__main__":
    main()
