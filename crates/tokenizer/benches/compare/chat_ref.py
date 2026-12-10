#!/usr/bin/env python3
"""The reference of the chat-template cell: Transformers' `apply_chat_template` on the same conversations.

    chat_ref.py MODEL_DIR chat.jsonl [--reps N] [--warm N] [--out FILE]

Prints the same JSON line per conversation as `smg chat`: the render alone (`tokenize=False`) and the
render with the encode (`tokenize=True`), in nanoseconds per call. This is the Python path most
serving stacks take (Jinja2 through Transformers, the encode through the `tokenizers` extension),
so the figure includes the interpreter; it is the reference for what a request pays, not a like-for-like
Rust comparison. Needs `transformers` and `jinja2`.
"""

import argparse
import json
import statistics
import time


def stats(samples):
    ordered = sorted(samples)

    def pick(q):
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))]

    return {
        "n": len(ordered),
        "min": ordered[0],
        "p50": statistics.median(ordered),
        "p90": pick(0.9),
        "p99": pick(0.99),
        "max": ordered[-1],
        "mean": statistics.fmean(ordered),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("conversations")
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--warm", type=int, default=20)
    parser.add_argument("--out")
    args = parser.parse_args()
    import transformers

    started = time.perf_counter()
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    load_ms = (time.perf_counter() - started) * 1e3
    written = []
    for line in open(args.conversations, encoding="utf-8"):
        case = json.loads(line)
        kwargs = {"add_generation_prompt": True}
        if case["tools"]:
            kwargs["tools"] = case["tools"]
        try:
            text = tokenizer.apply_chat_template(case["messages"], tokenize=False, **kwargs)
            ids = tokenizer.apply_chat_template(case["messages"], tokenize=True, **kwargs)
        except Exception as error:  # a template that refuses the conversation
            print(
                json.dumps({"cell": "chat", "case": case["name"], "error": repr(error)[:300]}),
                flush=True,
            )
            continue
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        for _ in range(args.warm):
            tokenizer.apply_chat_template(case["messages"], tokenize=False, **kwargs)
            tokenizer.apply_chat_template(case["messages"], tokenize=True, **kwargs)
        render, both = [], []
        for _ in range(args.reps):
            t0 = time.perf_counter_ns()
            tokenizer.apply_chat_template(case["messages"], tokenize=False, **kwargs)
            render.append(time.perf_counter_ns() - t0)
            t0 = time.perf_counter_ns()
            tokenizer.apply_chat_template(case["messages"], tokenize=True, **kwargs)
            both.append(time.perf_counter_ns() - t0)
        print(
            json.dumps(
                {
                    "cell": "chat",
                    "case": case["name"],
                    "messages": len(case["messages"]),
                    "tools": len(case["tools"] or []),
                    "prompt_bytes": len(text.encode("utf-8")),
                    "prompt_tokens": len(ids),
                    "reps": args.reps,
                    "render_ns": stats(render),
                    "render_encode_ns": stats(both),
                    "load_ms": load_ms,
                    "backend": f"transformers {transformers.__version__}",
                }
            ),
            flush=True,
        )
        written.append({"name": case["name"], "text": text, "ids": list(ids)})
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for item in written:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
