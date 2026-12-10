#!/usr/bin/env python3
"""Assemble a corpus for the comparative harness from public text.

    corpus.py --news DIR --repo DIR --c-source DIR --models DIR --out DIR

The corpus the published tables ran on is recorded in corpus.json and is not stored here. This
script builds another one by the same recipe (README.md, "Corpus"), so a run on it is a new
experiment: pass `--any-corpus` to `run.py prepare`. The assembly is seeded: the same inputs give
the same files, and `manifest.json` under --out records the SHA-256 of every file written.

  --news      the XL-Sum test split as parquet, one `xlsum-<language>.parquet` per language
              (csebuetnlp/xlsum, refs/convert/parquet, <language>/test/0000.parquet)
  --repo      a git checkout whose tracked files are the code pool (Rust, Python, Go, shell, TOML,
              YAML, protobuf, JSON)
  --c-source  a directory of open-source C files (any tree; *.c below it)
  --models    the tokenizer files `run.py prepare` fetched: the DeepSeek V4.1 Flash vocabulary
              counts tokens, and the checkpoints' chat templates are the Jinja pool

Needs `pyarrow` and `tokenizers` (the counter only; no measured code runs here).
"""

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

LANGUAGES = {
    "ar": "arabic",
    "en": "english",
    "hi": "hindi",
    "ja": "japanese",
    "ko": "korean",
    "ru": "russian",
    "th": "thai",
    "zh": "chinese_simplified",
}
CLASSES = {"256": 256, "2k": 2_000, "32k": 32_000, "128k": 128_000, "500k": 500_000}
TEXTS = 33
ARTICLES = 400
PIECE = 6_000  # characters of one code piece
CODE = {
    "rust": ("*.rs",),
    "python": ("*.py",),
    "go": ("*.go",),
    "shell": ("*.sh",),
    "toml-yaml": ("*.toml", "*.yaml", "*.yml"),
    "proto": ("*.proto",),
    "json": ("*.json",),
}
FILES_PER_KIND = 150
SEED = 20261210


def pieces_of(text):
    """A file cut at line ends into pieces of about PIECE characters."""
    out, current, size = [], [], 0
    for line in text.splitlines(keepends=True):
        current.append(line)
        size += len(line)
        if size >= PIECE:
            out.append("".join(current))
            current, size = [], 0
    if size > 200:
        out.append("".join(current))
    return out


def read_news(directory):
    import pyarrow.parquet as pq

    news = {}
    for code, name in LANGUAGES.items():
        table = pq.read_table(directory / f"xlsum-{name}.parquet", columns=["text"])
        texts = [t for t in table.column("text").to_pylist()[:ARTICLES] if t and t.strip()]
        news[code] = texts
    return news


def read_code(repo, c_source, models, rng):
    pools = {}
    for kind, patterns in CODE.items():
        names = subprocess.check_output(["git", "-C", str(repo), "ls-files", *patterns], text=True)
        names = sorted(names.split("\n"))
        rng.shuffle(names)
        found = []
        for name in names:
            if len(found) >= FILES_PER_KIND or not name:
                continue
            path = repo / name
            if not path.is_file() or path.stat().st_size > 400_000 or path.name.endswith(".lock"):
                continue
            try:
                found.append(path.read_text(encoding="utf-8"))
            except UnicodeDecodeError:
                continue
        pools[kind] = [piece for text in found for piece in pieces_of(text)]
    c_files = sorted(c_source.rglob("*.c"))
    rng.shuffle(c_files)
    c_texts = []
    for path in c_files[:FILES_PER_KIND]:
        try:
            c_texts.append(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            continue
    pools["c"] = [piece for text in c_texts for piece in pieces_of(text)]
    jinja = []
    for directory in sorted(models.iterdir()):
        template = directory / "chat_template.jinja"
        if template.exists():
            jinja.append(template.read_text(encoding="utf-8"))
        config = directory / "tokenizer_config.json"
        if config.exists():
            value = json.loads(config.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(value, str):
                jinja.append(value)
    pools["jinja"] = [piece for text in dict.fromkeys(jinja) for piece in pieces_of(text)]
    return pools


CITIES = ["Lisbon", "Nairobi", "大阪", "Đà Nẵng", "São Paulo", "Reykjavík", "القاهرة", "서울"]
TOOLS = ["get_weather", "search_flights", "run_sql", "create_ticket", "read_file", "send_email"]


def tool_call(rng):
    """One generated tool-call payload: an assistant message with one to three calls."""
    calls = []
    for _ in range(rng.randint(1, 3)):
        arguments = {
            "location": rng.choice(CITIES),
            "limit": rng.randint(1, 500),
            "threshold": round(rng.uniform(-1e3, 1e3), rng.randint(0, 6)),
            "strict": rng.random() < 0.5,
            "tags": [
                rng.choice(["alpha", "β", "prod", "eu-west-1", "🚀"])
                for _ in range(rng.randint(0, 4))
            ],
            "query": "SELECT id, name FROM t WHERE x > %d ORDER BY id LIMIT %d;"  # noqa: UP031
            % (rng.randint(0, 99), rng.randint(1, 50)),
            "nested": {
                "path": f"/var/lib/{rng.getrandbits(32):08x}/{rng.choice(TOOLS)}.json",
                "retry": None,
            },
        }
        keys = rng.sample(sorted(arguments), rng.randint(2, len(arguments)))
        calls.append(
            {
                "id": f"call_{rng.getrandbits(64):016x}",
                "type": "function",
                "function": {
                    "name": rng.choice(TOOLS),
                    "arguments": json.dumps({k: arguments[k] for k in keys}, ensure_ascii=False),
                },
            }
        )
    indent = rng.choice([None, 2])
    return json.dumps(
        {"role": "assistant", "content": None, "tool_calls": calls},
        ensure_ascii=False,
        indent=indent,
    )


class Counter:
    """Token counts by the DeepSeek V4.1 Flash vocabulary, special tokens not added."""

    def __init__(self, models):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(models / "deepseek-v4.1-flash" / "tokenizer.json"))
        self.known = {}

    def count(self, text):
        if text not in self.known:
            self.known[text] = len(self.tokenizer.encode(text, add_special_tokens=False).ids)
        return self.known[text]

    def cut(self, text, tokens):
        """The longest prefix found by bisection whose count is at most `tokens`."""
        if self.count(text) <= tokens:
            return text
        low, high = 0, len(text)
        while high - low > 8:
            middle = (low + high) // 2
            if len(self.tokenizer.encode(text[:middle], add_special_tokens=False).ids) <= tokens:
                low = middle
            else:
                high = middle
        return text[:low]


def draw(rng, news, pools):
    """One piece: news four times in ten, else code, configuration or a tool-call payload."""
    if rng.random() < 0.4:
        return rng.choice(news[rng.choice(sorted(news))])
    kind = rng.choice([*sorted(pools), "tool-call"])
    if kind == "tool-call":
        return "\n".join(tool_call(rng) for _ in range(rng.randint(1, 6)))
    return rng.choice(pools[kind])


def assemble(rng, counter, news, pools, target):
    parts, total = [], 0
    while total < target:
        piece = draw(rng, news, pools)
        size = counter.count(piece)
        if total + size > target:
            piece = counter.cut(piece, target - total)
            size = counter.count(piece)
            if size == 0:
                break
            parts.append(piece)
            total += size
            break
        parts.append(piece)
        total += size
    return "\n\n".join(parts)


def scalars(rng, count, low, high):
    out = []
    while len(out) < count:
        value = rng.randint(low, high)
        if not 0xD800 <= value <= 0xDFFF:
            out.append(chr(value))
    return "".join(out)


def parity(rng, news, pools):
    """The parity strings: (class, text) pairs, in a seeded order."""
    items = []
    for code, texts in news.items():
        for text in rng.sample(texts, 150):
            items.append((f"nat-{code}", text))
        for text in rng.sample(texts, 50):
            start = rng.randint(0, max(0, len(text) - 200))
            items.append((f"nat-{code}-short", text[start : start + rng.randint(1, 200)]))
    people = "👩👨🧑👧👦"
    tones = ["", "\U0001f3fb", "\U0001f3fd", "\U0001f3ff"]
    things = "💻🚀🔬🎨✈️⚕️🌾"
    for _ in range(150):
        parts = []
        for _ in range(rng.randint(1, 12)):
            sequence = rng.choice(people) + rng.choice(tones)
            for _ in range(rng.randint(0, 3)):
                sequence += "‍" + rng.choice(people + things)
            parts.append(sequence + rng.choice(["", " ", "️", "🇯🇵", "🏳️‍🌈", " ok "]))
        items.append(("emoji-zwj", "".join(parts)))
    marks = [chr(c) for c in range(0x300, 0x370)]
    for _ in range(150):
        text = "".join(
            rng.choice("aeiounyAEIOUcszкириหก가")
            + "".join(rng.choice(marks) for _ in range(rng.randint(0, 5)))
            for _ in range(rng.randint(1, 80))
        )
        items.append(("combining", text))
    for kind in sorted(pools):
        take = min(80, len(pools[kind]))
        for text in rng.sample(pools[kind], take):
            items.append((f"code-{kind}", text))
    for _ in range(150):
        items.append(("tool-call", tool_call(rng)))
    blanks = [" ", "  ", "\t", "\n", "\r\n", " ", "　", " ", "    ", "\n\n\n"]
    for _ in range(120):
        text = "".join(
            rng.choice(blanks) * rng.randint(1, 9) + rng.choice(["", "x", "fn", "。"])
            for _ in range(rng.randint(1, 60))
        )
        items.append(("whitespace", text))
    for _ in range(60):
        text = "".join(
            chr(rng.choice([*range(1, 32), 127, 0x85, 0x200B, 0xFEFF])) + rng.choice(["", "a", " "])
            for _ in range(rng.randint(1, 60))
        )
        items.append(("control", text))
    for _ in range(120):
        forms = [
            lambda: str(rng.randint(-(10**18), 10**18)),
            lambda: "%.*f" % (rng.randint(0, 12), rng.uniform(-1e6, 1e6)),  # noqa: UP031
            lambda: f"{rng.uniform(-1e30, 1e30):e}",
            lambda: f"0x{rng.getrandbits(64):x}",
            lambda: "%d.%d.%d.%d" % tuple(rng.randint(0, 255) for _ in range(4)),  # noqa: UP031
            lambda: (
                "2026-%02d-%02dT%02d:%02d:%02dZ"  # noqa: UP031
                % (
                    rng.randint(1, 12),
                    rng.randint(1, 28),
                    rng.randint(0, 23),
                    rng.randint(0, 59),
                    rng.randint(0, 59),
                )
            ),
            lambda: "١٢٣٤٥٦٧٨٩٠"[: rng.randint(1, 10)],
        ]
        items.append(
            (
                "numbers",
                rng.choice([" ", ", ", "\n", "\t"]).join(
                    rng.choice(forms)() for _ in range(rng.randint(1, 60))
                ),
            )
        )
    signs = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~…—–«»“”‘’、。「」《》¿¡§¶"
    for _ in range(120):
        items.append(
            (
                "punctuation",
                "".join(
                    rng.choice(signs) * rng.randint(1, 4) + rng.choice(["", " ", "a"])
                    for _ in range(rng.randint(1, 120))
                ),
            )
        )
    for _ in range(150):
        items.append(
            (
                "random-utf8",
                scalars(
                    rng, rng.randint(1, 400), 0x20, rng.choice([0x7F, 0x7FF, 0xFFFF, 0x10FFFF])
                ),
            )
        )
    for _ in range(150):
        items.append(
            ("random-bytes", rng.randbytes(rng.randint(1, 600)).decode("utf-8", "replace"))
        )
    special = ["�", "﻿", "\u0000", "\U0010ffff", "퟿", "", "‍", "‮", "­", "⁠"]
    for _ in range(60):
        items.append(
            (
                "special-scalars",
                "".join(
                    rng.choice(special) + rng.choice(["", "a", " ", "中"])
                    for _ in range(rng.randint(1, 40))
                ),
            )
        )
    rng.shuffle(items)
    return items


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("news", "repo", "c-source", "models", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(SEED)
    counter = Counter(args.models)
    news = read_news(args.news)
    pools = read_code(args.repo, args.c_source, args.models, rng)
    manifest = {
        "seed": SEED,
        "token_measure": "the DeepSeek V4.1 Flash vocabulary (tokenizer.json), special tokens not added",
        "news_articles": {code: len(texts) for code, texts in news.items()},
        "code_pieces": {kind: len(pieces) for kind, pieces in pools.items()},
        "classes": {},
    }
    for cls, target in CLASSES.items():
        directory = args.out / "perf" / cls
        directory.mkdir(parents=True, exist_ok=True)
        record = {"tokens": [], "bytes": 0, "non_ascii_bytes": 0, "sha256": {}}
        for index in range(TEXTS):
            if cls == "256":
                piece = draw(rng, news, pools)
                text = counter.cut(piece, rng.randint(96, 256))
            else:
                text = assemble(rng, counter, news, pools, target)
            data = text.encode("utf-8")
            name = f"{index:03d}.txt"
            (directory / name).write_bytes(data)
            record["tokens"].append(
                len(counter.tokenizer.encode(text, add_special_tokens=False).ids)
            )
            record["bytes"] += len(data)
            record["non_ascii_bytes"] += sum(1 for byte in data if byte >= 0x80)
            record["sha256"][name] = hashlib.sha256(data).hexdigest()
        tokens = record.pop("tokens")
        record["tokens_min"], record["tokens_max"] = min(tokens), max(tokens)
        record["first_text_bytes"] = (directory / "000.txt").stat().st_size
        record["non_ascii_bytes_percent"] = round(
            100 * record.pop("non_ascii_bytes") / record["bytes"], 1
        )
        manifest["classes"][cls] = record
        print(cls, record["tokens_min"], record["tokens_max"], record["bytes"], flush=True)
    items = parity(rng, news, pools)
    by_class = {}
    with (args.out / "parity.jsonl").open("w", encoding="utf-8") as handle:
        for index, (cls, text) in enumerate(items):
            by_class[cls] = by_class.get(cls, 0) + 1
            handle.write(
                json.dumps({"i": index, "cls": cls, "text": text}, ensure_ascii=False) + "\n"
            )
    data = (args.out / "parity.jsonl").read_bytes()
    manifest["parity"] = {
        "strings": len(items),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "by_class": dict(sorted(by_class.items())),
    }
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    print("parity", len(items))


if __name__ == "__main__":
    main()
