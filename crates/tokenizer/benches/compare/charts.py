#!/usr/bin/env python3
"""The figures of a run, as SVG: charts.py --summary summary.json --to DIR

Draws from `summary.json` (written by report.py) only. Colors are the fixed categorical slots of
one palette, one per implementation in every figure; values are printed beside the marks, so no
figure is read by color alone.
"""

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())
FAMILY = {m["name"]: m["family"] for m in MODELS}
ORDER = [m["name"] for m in MODELS]
CLASSES = ("256", "2k", "32k", "128k", "500k", "1m")
COLOR = {
    "smg": "#257de0",
    "fastokens": "#f47230",
    "gigatoken": "#00b894",
    "tokenizers": "#f2a600",
    "tiktoken-rs": "#ee7fac",
    "v1": "#6a4ce2",
    "transformers": "#f2a600",
}
LABEL = {
    "smg": "SMG",
    "fastokens": "fastokens",
    "gigatoken": "gigatoken",
    "tokenizers": "HF tokenizers 0.23",
    "tiktoken-rs": "tiktoken-rs",
    "v1": "HF tokenizers 1.0-rc",
    "transformers": "Transformers (Python)",
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
FONT = "font-family='Inter,Helvetica,Arial,sans-serif'"


def geomean(values):
    values = [v for v in values if v and v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else None


def text(x, y, value, size=13, anchor="start", color=INK, weight="400"):
    value = str(value).replace("&", "&amp;").replace("<", "&lt;")
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' fill='{color}' font-weight='{weight}' {FONT}>{value}</text>"  # noqa: E501


def frame(width, height, title, note, body):
    head = text(24, 34, title, 17, weight="600")
    foot = "".join(
        text(24, height - 14 - 16 * (len(note) - 1 - i), line, 11.5, color=MUTED)
        for i, line in enumerate(note)
    )
    return f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' width='{width}' height='{height}'><rect width='{width}' height='{height}' fill='#ffffff'/>{head}{''.join(body)}{foot}</svg>"  # noqa: E501


def shown(value):
    if value >= 100:
        return f"{value:,.0f}"
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def bars(title, note, groups, unit, log=False, width=860):
    """Horizontal bars: groups is [(group label, [(implementation, value)])]."""
    left, right, bar, gap, pad = 250, 300, 16, 4, 20
    top = 62
    values = [v for _, rows in groups for _, v in rows if v]
    if not values:
        return None
    high = max(values)
    low = min(values) / 2 if log else 0
    scale = (
        (lambda v: (math.log(v) - math.log(low)) / (math.log(high) - math.log(low)))
        if log
        else (lambda v: v / high)
    )
    span = width - left - right
    body, y = [], top
    for label, rows in groups:
        body.append(
            text(
                left - 12,
                y + (len(rows) * (bar + gap) - gap) / 2 + 4,
                label,
                13,
                "end",
                weight="600",
            )
        )
        for name, value in rows:
            if value:
                w = max(3, span * scale(value))
                body.append(
                    f"<path d='M{left},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{bar - 8} a4,4 0 0 1 -4,4 h-{w - 4:.1f} z' fill='{COLOR[name]}'/>"  # noqa: E501
                )
                body.append(
                    text(
                        left + w + 8, y + bar - 3.5, f"{shown(value)} {unit}  ·  {LABEL[name]}", 12
                    )
                )
            else:
                body.append(
                    text(
                        left + 8, y + bar - 3.5, f"not supported  ·  {LABEL[name]}", 12, color=MUTED
                    )
                )
            y += bar + gap
        y += pad - gap
    body.append(
        f"<line x1='{left}' y1='{top - 6}' x2='{left}' y2='{y - pad + 6}' stroke='{MUTED}' stroke-width='1'/>"
    )
    return frame(width, y + 24 + 16 * len(note), title, note, body)


def lines(title, note, panels, ylabel, width=860):
    """Small multiples of lines on a shared log axis: panels is [(panel title, {name: [value per class]})]."""
    values = [v for _, series in panels for row in series.values() for v in row if v]
    low, high = min(min(values), 0.5), max(max(values), 2)
    ticks = [t for t in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if low / 1.3 <= t <= high * 1.3]
    low, high = min(ticks + [low]), max(ticks + [high])
    top, plot, left = 86, 300, 64
    each = (width - left - 24) / len(panels)
    inner = each - 150

    def sy(v):
        return top + plot * (1 - (math.log(v) - math.log(low)) / (math.log(high) - math.log(low)))

    body = [text(24, 58, ylabel, 12, color=MUTED)]
    for index, (name, series) in enumerate(panels):
        x0 = left + index * each

        def sx(i):
            return x0 + inner * i / (len(CLASSES) - 1)

        body.append(text(x0, top - 10, name, 13, weight="600"))
        for tick in ticks:
            stroke = MUTED if tick == 1 else GRID
            body.append(
                f"<line x1='{x0}' y1='{sy(tick):.1f}' x2='{x0 + inner}' y2='{sy(tick):.1f}' stroke='{stroke}' stroke-width='1'/>"  # noqa: E501
            )
            if index == 0:
                body.append(text(x0 - 8, sy(tick) + 4, f"{tick:g}x", 11.5, "end", MUTED))
        for i, cls in enumerate(CLASSES):
            body.append(text(sx(i), top + plot + 18, cls, 11.5, "middle", MUTED))
        ends = []
        for column, row in series.items():
            points = [(sx(i), sy(v)) for i, v in enumerate(row) if v]
            if not points:
                continue
            path = " ".join(
                f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}" for k, (x, y) in enumerate(points)
            )
            body.append(
                f"<path d='{path}' fill='none' stroke='{COLOR[column]}' stroke-width='2' stroke-linejoin='round'/>"
            )
            body += [
                f"<circle cx='{x:.1f}' cy='{y:.1f}' r='4' fill='{COLOR[column]}' stroke='#fff' stroke-width='2'/>"
                for x, y in points
            ]
            ends.append([points[-1][1], column, [v for v in row if v][-1]])
        ends.sort()
        for k in range(1, len(ends)):  # keep the end labels apart
            ends[k][0] = max(ends[k][0], ends[k - 1][0] + 15)
        for y, column, value in ends:
            body.append(
                text(
                    x0 + inner + 10,
                    y + 4,
                    f"{LABEL[column]} {value:.1f}x"
                    if value < 10
                    else f"{LABEL[column]} {value:.0f}x",
                    11.5,
                )
            )
        body.append(
            text(x0 + inner / 2, top + plot + 38, "text size, tokens", 11.5, "middle", MUTED)
        )
    return frame(width, top + plot + 56 + 16 * len(note), title, note, body)


def save(path, svg):
    if svg:
        path.write_text(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    parser.add_argument("--machine", default="")
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    args.to.mkdir(parents=True, exist_ok=True)
    machine = args.machine
    enc = {tuple(k.split("|")): v for k, v in data["encode"].items()}
    families = [f for f in ORDER if any(k[0] == f for k in enc)]

    # 1. Encode: the reference's time over SMG's, geometric mean over a group of families, by size.
    plain = [
        m["name"] for m in MODELS if m["vocabulary"] == "byte-level BPE" and m["name"] in families
    ]
    other = [f for f in families if f not in plain]
    # A column whose own encoder declined a family's file measures another crate there.
    delegated = set(data.get("encode_firmness", {}).get("delegated", []))
    for tag, group, what in (
        (
            "bpe",
            plain,
            f"{len(plain)} byte-level BPE families (DeepSeek, Llama 3/4, gpt-oss, Qwen, GLM, MiniMax, MiMo)",
        ),
        (
            "other",
            other,
            f"{len(other)} other families (tekken, byte-fallback BPE, tiktoken file, WordPiece, Unigram)",
        ),
    ):
        panels = []
        for mode in ("cold", "warm"):
            series = {}
            for column in ("tokenizers", "tiktoken-rs", "v1", "gigatoken", "fastokens"):
                row = []
                for cls in CLASSES:
                    row.append(
                        geomean(
                            [
                                enc[(f, cls, mode)][column] / enc[(f, cls, mode)]["smg"]
                                for f in group
                                if column in enc.get((f, cls, mode), {})
                                and "smg" in enc[(f, cls, mode)]
                                and f"{f}|{column}" not in delegated
                            ]
                        )
                    )
                if any(row):
                    series[column] = row
            panels.append(
                (
                    f"{mode}: {'a different text every call' if mode == 'cold' else 'the same text every call'}",
                    series,
                )
            )
        note = [
            f"Above 1x SMG is faster. Geometric mean over {what}.",
            "Each line covers the families that implementation encodes itself. One core, median of the rounds.",  # noqa: E501
            machine,
        ]
        (args.to / f"encode-ratio-{tag}.svg").write_text(
            lines(
                "Encode time of each implementation relative to SMG (log scale)",
                note,
                panels,
                "implementation's ns per token divided by SMG's",
            )
        )

    # 2. Encode: absolute throughput on four families, 2k tokens, cold and warm.
    for mode in ("cold", "warm"):
        groups = []
        for family in (
            "llama-3.2-1b",
            "qwen3.6-27b",
            "gpt-oss-20b",
            "gemma-4-e2b-it",
            "kimi-k3",
            "bert-base-uncased",
        ):
            by = enc.get((family, "2k", mode), {})
            rows = [
                (c, 1000 / by[c] if c in by else None)
                for c in ("smg", "fastokens", "gigatoken", "v1", "tokenizers", "tiktoken-rs")
                if c in by or c in ("gigatoken",)
            ]
            groups.append((FAMILY[family], rows))
        note = [
            f"Millions of tokens per second on one core, 2,000-token texts, {mode} ({'a different text every call' if mode == 'cold' else 'the same text every call'}). Longer is faster.",  # noqa: E501
            machine,
        ]
        save(
            args.to / f"encode-2k-{mode}.svg",
            bars(f"Encode throughput, 2k-token requests, {mode}", note, groups, "Mtok/s"),
        )

    # 3. Decode and streaming: geometric mean over the families.
    dec = data["decode"]
    groups = []
    for name, label in (
        ("full decode, 2048 ids (ns/token)", "Full decode, 2,048 ids"),
        ("incremental decode, 2048 ids (ns/token)", "Streaming decode, per token"),
        ("64 streams: step p50 (ns)", "64 interleaved streams, per step"),
    ):
        rows = []
        for column in ("smg", "fastokens", "tokenizers", "tiktoken-rs"):
            values = [
                dec[f][name][column] for f in dec if name in dec[f] and column in dec[f][name]
            ]
            if values:
                rows.append((column, geomean(values)))
        groups.append((label, rows))
    note = [
        "Nanoseconds per token, geometric mean over the families each implementation loads (tiktoken-rs: two). Shorter is faster. Log scale.",  # noqa: E501
        "gigatoken has no streaming decoder and is not shown. " + machine,
    ]
    save(args.to / "decode.svg", bars("Decode and streaming decode", note, groups, "ns", log=True))

    # 4. Chat template.
    chat = data.get("chat", {})
    if chat:
        cases = []
        for cells in chat.values():
            cases += [c for c in cells if c not in cases]
        groups = []
        # Cells whose timed reference rendered another prompt than SMG's (report.py) stay out.
        other_form = set(data.get("chat_other_form", []))
        for case in cases:
            both = [
                f
                for f in chat
                if case in chat[f]
                and "smg" in chat[f][case]
                and "transformers" in chat[f][case]
                and f"{f}|{case}" not in other_form
            ]
            rows = [
                (column, geomean([chat[f][case][column]["render+encode us"] for f in both]))
                for column in ("smg", "transformers")
            ]
            tokens = geomean([chat[f][case]["smg"]["tokens"] for f in both])
            groups.append((f"{case} (~{tokens:,.0f} tok)", rows))
        note = [
            "Microseconds per call from messages to prompt token ids, geometric mean over the families both sides render. Log scale.",  # noqa: E501
            machine,
        ]
        save(
            args.to / "chat.svg",
            bars("Chat template: render and encode a conversation", note, groups, "µs", log=True),
        )

    # 5. Concurrency.
    thr = data.get("threads", {})
    if thr:
        groups = []
        for family in [f for f in ORDER if f in thr]:
            for count in [c for c in sorted(thr[family], key=int) if int(c) <= 4]:
                rows = [
                    (c, thr[family][count][c]["Mtok/s"])
                    for c in ("smg", "fastokens", "gigatoken", "tokenizers")
                    if c in thr[family][count]
                ]
                groups.append(
                    (f"{FAMILY[family]}, {count} thread{'s' if int(count) > 1 else ''}", rows)
                )
        note = [
            "Aggregate millions of tokens per second, N threads encoding 2k-token texts on one shared tokenizer, 4 cores.",  # noqa: E501
            machine,
        ]
        save(
            args.to / "threads.svg",
            bars("Concurrency: threads sharing one tokenizer", note, groups, "Mtok/s"),
        )

    # 6. Load time and memory.
    mem = data["memory"]
    groups = []
    for name, label in (
        ("load, ms", "Load time, ms"),
        ("resident after load, MB", "Resident memory after load, MB"),
        ("high-water mark after a 1m-token encode, MB", "Peak memory after a 1M-token encode, MB"),
    ):
        rows = []
        for column in ("smg", "fastokens", "gigatoken", "tokenizers"):
            values = [
                mem[f][column][name]
                for f in mem
                if column in mem[f]
                and name in mem[f][column]
                and "gigatoken" in mem[f]
                and "tokenizers" in mem[f]
            ]
            rows.append((column, geomean(values)))
        groups.append((label, rows))
    note = [
        "Geometric mean over the families all four implementations load. Shorter is better.",
        machine,
    ]
    save(args.to / "load-memory.svg", bars("Load time and memory", note, groups, ""))


if __name__ == "__main__":
    main()
