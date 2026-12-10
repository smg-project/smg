#!/usr/bin/env python3
"""A run's raw lines as one summary: report.py --output DIR --to DIR

Reads `--output/raw/*.jsonl` (written by `run.py run` and `ext.py`) and writes `summary.json` (every
median the tables hold) and `RESULTS.md` under --to. A figure is the median over a cell's rounds of the
cell's own p50. A margin is the reference's time divided by SMG's, minus one, in percent: positive
means SMG is faster. This is a reader for a run with any set of columns; `tables.py` stays the writer
of the crate README's tables.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text())
FAMILY = {m["name"]: m["family"] for m in MODELS}
VOCABULARY = {m["name"]: m["vocabulary"] for m in MODELS}
ORDER = [m["name"] for m in MODELS]
CLASSES = ("256", "2k", "32k", "128k", "500k", "1m")
REFERENCES = ("fastokens", "gigatoken", "tokenizers", "v1", "tiktoken-rs")
BAND = 20.0  # two builds of one source differ by about this much on a cell (README.md)


def records(path):
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def median(values):
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return statistics.median(values) if values else None


def margin(reference, ours):
    return None if reference is None or ours is None or ours == 0 else (reference / ours - 1) * 100


def num(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def signed(value):
    return "-" if value is None else f"{value:+.0f}"


def geomean(ratios):
    ratios = [r for r in ratios if r and r > 0]
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else None


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def encode(raw):
    """(family, class, mode) -> column -> median ns per token; plus the token counts per column."""
    rounds, tokens = defaultdict(lambda: defaultdict(list)), defaultdict(dict)
    backends = defaultdict(set)
    for record in records(raw / "encode.jsonl"):
        ctx, out = record["ctx"], record["out"]
        if ctx["rc"] != 0 or not out or "ns_per_tok" not in out:
            continue
        column = ctx["column"]
        # The v1 build on a file its pipeline declines takes another encoder: no v1 figure.
        if column == "v1" and "hf:v1" not in out["backend"]:
            continue
        key = (ctx["family"], out["class"], out["mode"])
        rounds[key][column].append(out["ns_per_tok"]["p50"])
        tokens[key][column] = (out["reps"], out["total_tokens"])
        backends[(ctx["family"], column)].add(out["backend"])
    medians = {k: {c: median(v) for c, v in by.items()} for k, by in rounds.items()}
    return medians, tokens, rounds, backends


def firmness(enc, rounds, backends):
    """How far the encode figures can be leaned on: the checks a reader would ask for.

    - `delegated`: (family, column) pairs where the column's own encoder declined the file and
      another crate did the work, so the cell measures that other crate.
    - per mode, SMG against the fastest column that is not an SMG build: ahead of it by more
      than the band, inside the band, behind by more than the band.
    - per mode, the cells where the same column is fastest in every round, and the spread
      (slowest round / fastest round) of a column's figure on a cell.
    - per vocabulary group, the geometric mean of reference time / SMG time, with the delegated
      cells left out.
    """
    delegated = sorted(
        f"{family}|{column}"
        for (family, column), names in backends.items()
        if any("declined" in name for name in names)
    )
    out = {"delegated": delegated, "modes": {}, "groups": {}}
    for mode in ("cold", "warm"):
        cells = {k: by for k, by in enc.items() if k[2] == mode and "smg" in by}
        ahead = inside = behind = 0
        for by in cells.values():
            others = [v for c, v in by.items() if c not in ("smg", "v1")]
            if not others:
                continue
            m = margin(min(others), by["smg"])
            ahead += m > BAND
            behind += m < -BAND
            inside += -BAND <= m <= BAND
        same = compared = always = never = 0
        spreads = []
        for key in cells:
            per = {c: v for c, v in rounds[key].items() if c != "v1"}
            count = min(len(v) for v in per.values())
            spreads += [max(v) / min(v) for v in per.values() if len(v) > 1 and min(v) > 0]
            if count < 2:
                continue
            winners = {min(per, key=lambda c: per[c][i]) for i in range(count)}
            compared += 1
            same += len(winners) == 1
            always += winners == {"smg"}
            never += "smg" not in winners
        spreads.sort()
        out["modes"][mode] = {
            "cells": len(cells),
            "smg_ahead_of_best_other": ahead,
            "inside_band_of_best_other": inside,
            "smg_behind_best_other": behind,
            "cells_with_rounds": compared,
            "same_fastest_column_every_round": same,
            "smg_fastest_every_round": always,
            "smg_fastest_in_no_round": never,
            "round_spread_median": spreads[len(spreads) // 2] if spreads else None,
            "round_spread_p90": spreads[int(len(spreads) * 0.9)] if spreads else None,
        }
    for group, members in (
        ("byte-level BPE", [f for f in ORDER if VOCABULARY[f] == "byte-level BPE"]),
        ("other vocabularies", [f for f in ORDER if VOCABULARY[f] != "byte-level BPE"]),
    ):
        out["groups"][group] = {"families": len(members)}
        for mode in ("cold", "warm"):
            for column in REFERENCES:
                ratios = [
                    by[column] / by["smg"]
                    for (family, _cls, m), by in enc.items()
                    if m == mode
                    and family in members
                    and "smg" in by
                    and column in by
                    and f"{family}|{column}" not in delegated
                ]
                if ratios:
                    out["groups"][group][f"{mode}|{column}"] = {
                        "cells": len(ratios),
                        "geomean_ratio": geomean(ratios),
                    }
    return out


def decode(raw):
    found = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for record in records(raw / "decode.jsonl"):
        ctx, out = record["ctx"], record["out"]
        if ctx["rc"] != 0 or not out:
            continue
        if out.get("inc_eq_full") is False or out.get("inc_ne_full"):
            continue
        column, family, cell = ctx["column"], ctx["family"], out["cell"]
        if column == "v1":
            continue  # the v1 build shares SMG's decoder

        def put(name, value):
            return found[family][name][column].append(value)

        if cell == "dec":
            tag = f"{out['len']}"
            put(f"full decode, {tag} ids (ns/token)", out["full_ns_per_tok"]["p50"])
            put(f"incremental decode, {tag} ids (ns/token)", out["inc_ns_per_tok"]["p50"])
            if out["len"] == 2048:
                put("first delta of one stream (ns)", out["first_delta_ns"]["p50"])
        elif cell == "stream":
            put("64 streams: step p50 (ns)", out["step_ns"]["p50"])
            put("64 streams: step p99 (ns)", out["step_ns"]["p99"])
            put("64 streams: first delta (ns)", out["first_delta_wall_ns"]["p50"])
        elif cell == "batch":
            put("batch loop (Mtok/s)", out["loop_tok_per_s"]["p50"] / 1e6)
            if out.get("api"):
                put("batch call (Mtok/s)", out["api_tok_per_s"]["p50"] / 1e6)
    return {
        f: {n: {c: median(v) for c, v in by.items()} for n, by in cells.items()}
        for f, cells in found.items()
    }


def memory(raw):
    """The load and memory figures, and the (family, column) cells the 64-thread phase did not survive.

    A process the kernel killed for lack of memory has no line. `memory-8-threads.jsonl`, where a run
    has it, holds the same cell with 8 threads for those processes: it gives their figures before the
    thread phases (the high-water mark, the allocator calls), not a growth per thread.
    """
    found, killed = defaultdict(dict), []

    def read(path, threads_phase):
        for record in records(path):
            ctx, out = record["ctx"], record["out"]
            if ctx["column"] == "v1":
                continue
            if ctx["rc"] != 0 or not out:
                if threads_phase and ctx["rc"] == -9:
                    killed.append((ctx["family"], ctx["column"]))
                continue
            slot = found[ctx["family"]].setdefault(ctx["column"], {})
            if out["cell"] == "info":
                slot["load, ms"] = out["load_ms"]
                slot["resident after load, MB"] = out["rss_kb_after"] / 1024
            elif out["cell"] == "mem":
                slot["high-water mark after a 1m-token encode, MB"] = out["hwm_kb_after_1m"] / 1024
                slot["allocator calls, one 2k-token encode"] = out["allocs_2k_encode"]
                if threads_phase:
                    slot["growth per thread, 64 threads on one tokenizer, kB"] = out[
                        "growth_kb_per_thread_shared"
                    ]
                    slot["resident level per thread, a tokenizer per thread, MB"] = (
                        out["level_kb_per_thread_own"] / 1024
                    )

    read(raw / "memory.jsonl", True)
    read(raw / "memory-8-threads.jsonl", False)
    return found, killed


def threads(raw):
    found = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for record in records(raw / "threads.jsonl"):
        ctx, out = record["ctx"], record["out"]
        if ctx["rc"] != 0 or not out:
            continue
        slot = found[ctx["family"]][out["threads"]][ctx["column"]]
        slot["Mtok/s"].append(out["aggregate_tok_per_s"] / 1e6)
        slot["p50 us"].append(out["ns_per_op"]["p50"] / 1e3)
        slot["p99 us"].append(out["ns_per_op"]["p99"] / 1e3)
    return {
        f: {
            t: {c: {k: median(v) for k, v in s.items()} for c, s in by.items()}
            for t, by in ts.items()
        }
        for f, ts in found.items()
    }


def chat(raw):
    found = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    same, errors = {}, {}
    for record in records(raw / "chat.jsonl"):
        ctx, out = record["ctx"], record["out"]
        if not out:
            errors[(ctx["family"], ctx["column"])] = (ctx.get("stderr") or "").strip().splitlines()[
                -1:
            ] or ["no output"]
            continue
        if "error" in out:
            errors[(ctx["family"], ctx["column"])] = [out["error"][:160]]
            continue
        slot = found[ctx["family"]][out["case"]][ctx["column"]]
        slot["render us"].append(out["render_ns"]["p50"] / 1e3)
        slot["render+encode us"].append(out["render_encode_ns"]["p50"] / 1e3)
        slot["tokens"].append(out["prompt_tokens"])
        same[(ctx["family"], out["case"])] = (ctx["same_text"], ctx["same_ids"])
    cells = {
        f: {
            k: {c: {n: median(v) for n, v in s.items()} for c, s in by.items()}
            for k, by in cs.items()
        }
        for f, cs in found.items()
    }
    return cells, same, errors


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--to", type=Path, required=True)
    args = parser.parse_args()
    raw = args.output / "raw"
    args.to.mkdir(parents=True, exist_ok=True)
    enc, tokens, enc_rounds, enc_backends = encode(raw)
    dec, thr = decode(raw), threads(raw)
    mem, killed = memory(raw)
    chat_cells, chat_same, chat_errors = chat(raw)
    families = [f for f in ORDER if any(k[0] == f for k in enc)]
    columns = [c for c in REFERENCES if any(c in by for by in enc.values())]
    text = [
        "# Comparative tokenizer benchmark: this run\n",
        "Written by `report.py` from the raw lines of `run.py run` and `ext.py`; README.md says what a cell measures.\n",  # noqa: E501
    ]
    summary = {
        "encode": {},
        "encode_summary": {},
        "decode": dec,
        "memory": mem,
        "threads": thr,
        "chat": chat_cells,
    }

    # Encode: one table per mode, SMG's figure and the margin against every reference.
    for mode in ("cold", "warm"):
        text.append(
            f"\n## Encode, {mode} (SMG ns per token; in brackets the margin in % vs {' / '.join(columns)})\n"
        )
        rows = []
        for family in families:
            row = [FAMILY[family], VOCABULARY[family]]
            for cls in CLASSES:
                by = enc.get((family, cls, mode), {})
                ours = by.get("smg")
                margins = " / ".join(signed(margin(by.get(c), ours)) for c in columns)
                row.append(f"{num(ours)} ({margins})")
                summary["encode"][f"{family}|{cls}|{mode}"] = by
            rows.append(row)
        text.append(table(["family", "vocabulary", *CLASSES], rows))
    # Encode: every implementation's absolute figure at two sizes.
    for mode in ("cold", "warm"):
        for cls in ("2k", "128k"):
            text.append(f"\n## Encode, {mode}, {cls} class: every implementation (ns per token)\n")
            rows = [
                [FAMILY[f], *[num(enc.get((f, cls, mode), {}).get(c)) for c in ("smg", *columns)]]
                for f in families
            ]
            text.append(table(["family", "SMG", *columns], rows))
    # Encode: the count of cells and the geometric mean of the ratios, per reference and mode.
    text.append("\n## Encode: SMG against each reference over all cells\n")
    rows = []
    for mode in ("cold", "warm"):
        cells = {k: by for k, by in enc.items() if k[2] == mode and "smg" in by}
        best = sum(
            1 for by in cells.values() if all(by["smg"] <= v for c, v in by.items() if c != "smg")
        )
        summary["encode_summary"][mode] = {"cells": len(cells), "smg_fastest": best, "against": {}}
        for column in columns:
            margins = [margin(by[column], by["smg"]) for by in cells.values() if column in by]
            ahead = sum(1 for m in margins if m > BAND)
            behind = sum(1 for m in margins if m < -BAND)
            mean = geomean([by[column] / by["smg"] for by in cells.values() if column in by])
            summary["encode_summary"][mode]["against"][column] = {
                "cells": len(margins),
                "ahead": ahead,
                "behind": behind,
                "inside": len(margins) - ahead - behind,
                "geomean_ratio": mean,
                "min_margin": min(margins, default=None),
                "max_margin": max(margins, default=None),
            }
            rows.append(
                [
                    mode,
                    column,
                    len(margins),
                    ahead,
                    len(margins) - ahead - behind,
                    behind,
                    f"{num(mean, 2)}x",
                    f"{signed(min(margins, default=None))} .. {signed(max(margins, default=None))}",
                ]
            )
        rows.append([mode, "**SMG fastest of all columns**", len(cells), best, "", "", "", ""])
    text.append(
        table(
            [
                "mode",
                "reference",
                "cells",
                f"SMG ahead by more than {BAND:.0f} %",
                "inside the band",
                "SMG behind by more than the band",
                "geometric mean of reference time / SMG time",
                "margin range, %",
            ],
            rows,
        )
    )
    # Encode: how firm the figures are.
    firm = firmness(enc, enc_rounds, enc_backends)
    summary["encode_firmness"] = firm
    text.append("\n## Encode: how firm the figures are\n")
    if firm["delegated"]:
        names = ", ".join(
            f"{FAMILY[x.split('|')[0]]} ({x.split('|')[1]})" for x in firm["delegated"]
        )
        text.append(
            f"A column whose own encoder declined the file, so another crate did the work: {names}."
            " These cells stay in the tables above and are left out of the group means below.\n"
        )
    rows = [
        [
            mode,
            v["cells"],
            v["smg_ahead_of_best_other"],
            v["inside_band_of_best_other"],
            v["smg_behind_best_other"],
            f"{v['same_fastest_column_every_round']} of {v['cells_with_rounds']}",
            v["smg_fastest_every_round"],
            v["smg_fastest_in_no_round"],
            f"{num(v['round_spread_median'], 2)}x / {num(v['round_spread_p90'], 2)}x",
        ]
        for mode, v in firm["modes"].items()
    ]
    text.append(
        table(
            [
                "mode",
                "cells",
                f"SMG ahead of the fastest other implementation by more than {BAND:.0f} %",
                "inside the band",
                "SMG behind it by more than the band",
                "cells with the same fastest column in every round",
                "cells where SMG is fastest in every round",
                "cells where SMG is fastest in no round",
                "a column's slowest round / fastest round on a cell: median / 90th percentile",
            ],
            rows,
        )
    )
    text.append("\nGeometric mean of reference time / SMG time by vocabulary group:\n")
    rows = []
    for group, v in firm["groups"].items():
        for column in REFERENCES:
            cold, warm = v.get(f"cold|{column}"), v.get(f"warm|{column}")
            if cold or warm:
                rows.append(
                    [
                        group,
                        column,
                        (cold or warm)["cells"],
                        f"{num(cold['geomean_ratio'], 2)}x" if cold else "",
                        f"{num(warm['geomean_ratio'], 2)}x" if warm else "",
                    ]
                )
    text.append(table(["group", "reference", "cells per mode", "cold", "warm"], rows))

    # Token counts: a column that counts another number of tokens on a cell does other work.
    differing = defaultdict(set)
    for (family, cls, mode), by in tokens.items():
        for column, count in by.items():
            # Columns that took another number of repetitions encoded other texts of a cold cell.
            if "smg" in by and count[0] == by["smg"][0] and count[1] != by["smg"][1]:
                differing[(family, column)].add(cls)
    text.append("\n## Encode: cells where a column's token count differs from SMG's\n")
    if differing:
        ordered = sorted(differing.items(), key=lambda item: (ORDER.index(item[0][0]), item[0][1]))
        text.append(
            table(
                ["family", "column", "classes"],
                [
                    [FAMILY[f], c, ", ".join(x for x in CLASSES if x in classes)]
                    for (f, c), classes in ordered
                ],
            )
        )
    else:
        text.append("None: every column counts the same tokens on every cell.\n")
    summary["token_count_differs"] = {f"{f}|{c}": sorted(v) for (f, c), v in differing.items()}

    # Decode, streaming, batch.
    names = sorted({n for cells in dec.values() for n in cells})
    dec_columns = [
        c
        for c in ("fastokens", "gigatoken", "tokenizers", "tiktoken-rs")
        if any(c in by for cells in dec.values() for by in cells.values())
    ]
    summary["decode_summary"] = {}
    for name in names:
        better = "Mtok/s" in name
        text.append(f"\n## {name}: SMG and every reference\n")
        rows = []
        for family in [f for f in ORDER if f in dec]:
            by = dec[family].get(name, {})
            rows.append([FAMILY[family], *[num(by.get(c)) for c in ("smg", *dec_columns)]])
        text.append(table(["family", "SMG", *dec_columns], rows))
        summary["decode_summary"][name] = {}
        for column in dec_columns:
            ratios = [
                (by[name]["smg"] / by[name][column])
                if better
                else (by[name][column] / by[name]["smg"])
                for by in dec.values()
                if name in by
                and "smg" in by[name]
                and column in by[name]
                and by[name]["smg"]
                and by[name][column]
            ]
            summary["decode_summary"][name][column] = {
                "families": len(ratios),
                "geomean_ratio": geomean(ratios),
                "min": min(ratios, default=None),
                "max": max(ratios, default=None),
            }

    # Load and memory.
    names = [
        "load, ms",
        "resident after load, MB",
        "high-water mark after a 1m-token encode, MB",
        "allocator calls, one 2k-token encode",
        "growth per thread, 64 threads on one tokenizer, kB",
        "resident level per thread, a tokenizer per thread, MB",
    ]
    mem_columns = [
        c
        for c in ("smg", "fastokens", "gigatoken", "tokenizers", "tiktoken-rs")
        if any(c in by for by in mem.values())
    ]
    text.append(f"\n## Load and memory (each cell: {' / '.join(mem_columns)})\n")
    rows = [
        [
            FAMILY[f],
            *[
                " / ".join(
                    num(mem[f].get(c, {}).get(n), 0 if "kB" in n or "calls" in n else 1)
                    for c in mem_columns
                )
                for n in names
            ],
        ]
        for f in ORDER
        if f in mem
    ]
    text.append(table(["family", *names], rows))
    if killed:
        text.append(
            "\nKilled by the kernel for lack of memory in the phase with 64 threads and a tokenizer per thread (no per-thread figure; the other figures come from the same cell with 8 threads): "  # noqa: E501
            + "; ".join(f"{FAMILY[f]} ({c})" for f, c in killed)
            + ".\n"
        )
    summary["memory_killed"] = [f"{f}|{c}" for f, c in killed]
    summary["memory_summary"] = {}
    for name in names:
        summary["memory_summary"][name] = {}
        for column in mem_columns[1:]:
            ratios = [
                mem[f][column][name] / mem[f]["smg"][name]
                for f in mem
                if "smg" in mem[f]
                and column in mem[f]
                and name in mem[f][column]
                and mem[f]["smg"].get(name)
            ]
            summary["memory_summary"][name][column] = {
                "families": len(ratios),
                "geomean_ratio": geomean(ratios),
                "min": min(ratios, default=None),
                "max": max(ratios, default=None),
            }

    # Concurrency.
    if thr:
        counts = sorted({t for ts in thr.values() for t in ts})
        thr_columns = [
            c
            for c in ("smg", "fastokens", "gigatoken", "tokenizers")
            if any(c in by for ts in thr.values() for by in ts.values())
        ]
        text.append(
            f"\n## Concurrency: N threads on one shared tokenizer, 2k-token texts, cold (aggregate Mtok/s; in brackets the p99 of one encode in microseconds). Columns: {' / '.join(thr_columns)}\n"  # noqa: E501
        )
        rows = []
        for family in [f for f in ORDER if f in thr]:
            for column in thr_columns:
                rows.append(
                    [
                        FAMILY[family],
                        "SMG" if column == "smg" else column,
                        *[
                            f"{num(thr[family].get(t, {}).get(column, {}).get('Mtok/s'), 2)} ({num(thr[family].get(t, {}).get(column, {}).get('p99 us'), 0)})"  # noqa: E501
                            for t in counts
                        ],
                    ]
                )
        text.append(table(["family", "implementation", *[f"{t} threads" for t in counts]], rows))

    # Chat templates.
    if chat_cells:
        text.append(
            "\n## Chat template: SMG `apply_chat_template` and Transformers `apply_chat_template` (microseconds per call: render / render + encode; in brackets Transformers' time divided by SMG's)\n"  # noqa: E501
        )
        cases = []
        for cells in chat_cells.values():
            cases += [c for c in cells if c not in cases]
        rows, ratios = [], defaultdict(list)
        forms_file = args.to / "chat-forms.json"
        forms = json.loads(forms_file.read_text())["families"] if forms_file.exists() else {}
        for family in [f for f in ORDER if f in chat_cells]:
            row = [FAMILY[family]]
            for case in cases:
                by = chat_cells[family].get(case, {})
                ours, theirs = by.get("smg"), by.get("transformers")
                if not ours:
                    row.append("-")
                    continue
                cell = f"{num(ours['render us'])} / {num(ours['render+encode us'])}"
                if theirs:
                    a, b = (
                        theirs["render us"] / ours["render us"],
                        theirs["render+encode us"] / ours["render+encode us"],
                    )
                    equal = chat_same.get((family, case), (False, False))
                    form = forms.get(family, {}).get(case)
                    if form == "parts":
                        # chat_forms.py: SMG's prompt equals Transformers' on the parts form of
                        # the content; the timed reference rendered the string form, which is
                        # another prompt, so the cell stays out of the means.
                        note = ", reference timed on another content form"
                    else:
                        ratios[case].append((a, b))
                        note = "" if equal[1] else ", ids differ" if equal[0] else ", text differs"
                    cell += f" ({a:.0f}x / {b:.0f}x{note})"
                row.append(cell)
            rows.append(row)
        text.append(table(["family", *cases], rows))
        summary["chat_summary"] = {
            case: {
                "families": len(v),
                "render_geomean": geomean([a for a, _ in v]),
                "render_encode_geomean": geomean([b for _, b in v]),
            }
            for case, v in ratios.items()
        }
        summary["chat_other_form"] = sorted(
            f"{f}|{c}" for f, cs in forms.items() for c, form in cs.items() if form == "parts"
        )
        summary["chat_same"] = {f"{f}|{c}": v for (f, c), v in chat_same.items()}
        summary["chat_errors"] = {f"{f}|{c}": v for (f, c), v in chat_errors.items()}
        text.append(
            "\n"
            + table(
                [
                    "conversation",
                    "families",
                    "render: geometric mean of Transformers / SMG",
                    "render + encode",
                ],
                [
                    [
                        c,
                        s["families"],
                        f"{num(s['render_geomean'])}x",
                        f"{num(s['render_encode_geomean'])}x",
                    ]
                    for c, s in summary["chat_summary"].items()
                ],
            )
        )
        if chat_errors:
            text.append(
                "\nNo figure:\n\n"
                + "".join(
                    f"- {FAMILY[f]}, {c}: {v[0]}\n" for (f, c), v in sorted(chat_errors.items())
                )
            )
    (args.to / "RESULTS.md").write_text("".join(text))
    (args.to / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
