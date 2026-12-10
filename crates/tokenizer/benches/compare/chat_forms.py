#!/usr/bin/env python3
"""Which form of message content makes Transformers render what SMG rendered.

A chat template can read a message's content as a string or as a list of parts
(`[{"type": "text", "text": ...}]`), and some templates treat the two differently (one trims,
the other does not). SMG hands a template the form the template reads, the way a server does
for an OpenAI-style request; `ext.py chat` gave Transformers the strings as written. This
script renders every conversation with Transformers in both forms and files each of SMG's
prompts as equal to the string form, to the parts form, to both or to neither.

    python3 chat_forms.py --corpus CORPUS --models MODELS --output OUT --to DIR

Reads the prompts `ext.py chat` kept under `OUT/chat/`; writes `DIR/chat-forms.json`.
"""

import argparse
import json
from pathlib import Path


def parts(messages):
    out = []
    for message in messages:
        message = dict(message)
        if isinstance(message.get("content"), str):
            message["content"] = [{"type": "text", "text": message["content"]}]
        out.append(message)
    return out


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    with (args.corpus / "chat.jsonl").open(encoding="utf-8") as handle:
        cases = [json.loads(line) for line in handle if line.strip()]
    found, counts = {}, {"string": 0, "parts": 0, "both": 0, "neither": 0, "no reference": 0}
    for kept in sorted((args.output / "chat").glob("*.smg.jsonl")):
        family = kept.name.removesuffix(".smg.jsonl")
        with kept.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        ours = {r["name"]: r for r in rows if "text" in r}
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(args.models / family))
        except Exception as error:  # noqa: BLE001 - any load failure is the answer
            found[family] = {"error": f"{type(error).__name__}"}
            counts["no reference"] += len(ours)
            continue
        found[family] = {}
        for case in cases:
            if case["name"] not in ours:
                continue

            def render(messages, case=case, tokenizer=tokenizer):
                try:
                    return tokenizer.apply_chat_template(
                        messages,
                        tools=case.get("tools"),
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                except Exception:  # noqa: BLE001 - a template that refuses the form
                    return None

            text = ours[case["name"]]["text"]
            as_string, as_parts = render(case["messages"]), render(parts(case["messages"]))
            if as_string is None and as_parts is None:
                verdict = "no reference"
            elif text == as_string and text == as_parts:
                verdict = "both"
            elif text == as_string:
                verdict = "string"
            elif text == as_parts:
                verdict = "parts"
            else:
                verdict = "neither"
            if verdict in ("string", "parts", "both"):
                reference = as_parts if verdict == "parts" else as_string
                ids = tokenizer.encode(reference, add_special_tokens=False)
                if ids != ours[case["name"]]["ids"]:
                    verdict += ", ids differ"
                    counts.setdefault(verdict, 0)
            found[family][case["name"]] = verdict
            counts[verdict] += 1
    args.to.mkdir(parents=True, exist_ok=True)
    result = {"counts": counts, "families": found}
    (args.to / "chat-forms.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
