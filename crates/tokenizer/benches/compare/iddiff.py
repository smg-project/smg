#!/usr/bin/env python3
"""Every string on which two columns give different token ids, and what the reference says.

`run.py ids` counts the strings on which a column equals the column smg. This script keeps the
strings: for each family it runs the parity cell of every column, lists each string on which a
column differs from smg, and asks the checkpoint's own Python tokenizer (Transformers
`AutoTokenizer` on the same files, `add_special_tokens=False`) for its ids, so each difference
is filed as "smg equals the reference", "the other column equals the reference" or "neither".

    python3 iddiff.py --corpus CORPUS --models MODELS --output OUT --to DIR

Writes `DIR/id-differences.jsonl` (one line per string and column) and `DIR/id-differences.md`.
No time is read: the columns of a family run side by side.
"""

import argparse
import json
import subprocess
import tempfile
import threading
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = ["smg", "v1", "fastokens", "gigatoken", "tokenizers", "tiktoken-rs"]
ONLY = {"tiktoken-rs": {"gpt-oss-20b", "kimi-k3"}}


def parity(binary, model, corpus, out):
    command = [str(binary), "parity", str(model), str(corpus), str(out), "--no-inc"]
    done = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    found = {}
    if out.exists():
        with out.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    break
                found[record["i"]] = record.get("ids")
    return done.returncode, found


def reference(model):
    """The checkpoint's Python tokenizer, or the reason there is none."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model))
    except Exception as error:  # noqa: BLE001 - any load failure is the answer
        return None, f"{type(error).__name__}: {str(error).splitlines()[0][:160]}"
    return (lambda text: tokenizer.encode(text, add_special_tokens=False)), type(tokenizer).__name__


def first_difference(a, b):
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return min(len(a), len(b))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    parser.add_argument("--families", default="")
    args = parser.parse_args()

    corpus = args.corpus / "parity.jsonl"
    texts, classes = {}, {}
    with corpus.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                texts[record["i"]] = record["text"]
                classes[record["i"]] = record.get("cls", "")
    families = json.loads((HERE / "models.json").read_text())
    names = [f["name"] for f in families]
    if args.families:
        names = args.families.split(",")

    args.to.mkdir(parents=True, exist_ok=True)
    rows, table = [], []
    for family in names:
        columns = [
            c
            for c in COLUMNS
            if (args.output / "bin" / c).exists() and family in ONLY.get(c, {family})
        ]
        results = {}
        with tempfile.TemporaryDirectory(dir=args.output) as scratch:

            def work(column, scratch=scratch, family=family):
                results[column] = parity(
                    args.output / "bin" / column,
                    args.models / family,
                    corpus,
                    Path(scratch) / f"{column}.jsonl",
                )

            workers = [threading.Thread(target=work, args=(c,)) for c in columns]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join()
        ours = results["smg"][1]
        oracle, oracle_name = None, "not loaded: no difference to judge"
        for column in columns[1:]:
            status, theirs = results[column]
            if not theirs:
                table.append([family, column, "did not load", "", "", "", ""])
                continue
            differing = [i for i in ours if theirs.get(i) != ours[i]]
            verdicts = Counter()
            for i in differing:
                if oracle is None and oracle_name.startswith("not loaded"):
                    oracle, oracle_name = reference(args.models / family)
                want = None
                if oracle is not None:
                    try:
                        want = list(oracle(texts[i]))
                    except Exception as error:  # noqa: BLE001
                        want = None
                        oracle_name = f"error: {type(error).__name__}"
                a, b = ours[i], theirs.get(i)
                if want is None:
                    verdict = "no reference"
                elif a == want:
                    verdict = "smg equals the reference"
                elif b == want:
                    verdict = "the other column equals the reference"
                else:
                    verdict = "neither equals the reference"
                verdicts[verdict] += 1
                at = first_difference(a or [], b or [])
                rows.append(
                    {
                        "family": family,
                        "column": column,
                        "i": i,
                        "class": classes[i],
                        "bytes": len(texts[i].encode()),
                        "smg_tokens": len(a) if a is not None else None,
                        "other_tokens": len(b) if b is not None else None,
                        "first_difference_at": at,
                        "smg_window": (a or [])[max(0, at - 2) : at + 4],
                        "other_window": (b or [])[max(0, at - 2) : at + 4],
                        "reference_window": (want or [])[max(0, at - 2) : at + 4],
                        "verdict": verdict,
                        "reference": oracle_name,
                    }
                )
            table.append(
                [
                    family,
                    column,
                    f"{len(ours) - len(differing)} of {len(ours)}",
                    str(verdicts["smg equals the reference"]),
                    str(verdicts["the other column equals the reference"]),
                    str(verdicts["neither equals the reference"]),
                    str(verdicts["no reference"]),
                ]
            )
        print(family, {c: len(results[c][1]) for c in columns}, flush=True)

    with (args.to / "id-differences.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    head = [
        "family",
        "column",
        "same ids as smg",
        "differs: smg = reference",
        "differs: other = reference",
        "differs: neither",
        "differs: no reference",
    ]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(row) + " |" for row in table]
    (args.to / "id-differences.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
