#!/usr/bin/env python3
"""Write the conversations of the chat-template cell: chat_cases.py --corpus DIR --out chat.jsonl

One `{"name", "messages", "tools"}` object per line, built from the corpus's parity strings with a
fixed seed. Tool-call arguments are objects, the form a chat template reads.
"""

import argparse
import json
import random
from pathlib import Path

TOOLS = [
    ("get_weather", "Current weather for a city.", {"city": "string", "unit": "string"}),
    (
        "search_flights",
        "Search flights between two airports.",
        {"origin": "string", "destination": "string", "date": "string", "max_price": "number"},
    ),
    ("run_sql", "Run a read-only SQL query.", {"query": "string", "limit": "integer"}),
    (
        "create_ticket",
        "Open a support ticket.",
        {"title": "string", "body": "string", "priority": "string"},
    ),
    ("read_file", "Read a file from the workspace.", {"path": "string"}),
    ("send_email", "Send an email.", {"to": "string", "subject": "string", "body": "string"}),
    ("web_search", "Search the web.", {"query": "string", "top_k": "integer"}),
    ("calculator", "Evaluate an arithmetic expression.", {"expression": "string"}),
]


def tool(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": v, "description": f"The {k}."} for k, v in properties.items()
                },
                "required": sorted(properties)[:1],
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(7)
    by_class = {}
    with (args.corpus / "parity.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            by_class.setdefault(item["cls"], []).append(item["text"])
    english = by_class["nat-en"]
    mixed = [
        t
        for c in ("nat-en", "nat-zh", "nat-ja", "nat-ru", "nat-ar", "code-python", "code-rust")
        for t in by_class[c]
    ]
    system = "You are a careful assistant. Answer briefly and cite the passage you used."
    tools = [tool(*t) for t in TOOLS]

    def turns(count, pool, size):
        out = []
        for index in range(count):
            role = "user" if index % 2 == 0 else "assistant"
            out.append({"role": role, "content": rng.choice(pool)[:size]})
        return out

    def agent(steps):
        out = [
            {
                "role": "user",
                "content": "Plan a trip to Lisbon next week and file the booking ticket.",
            }
        ]
        for step in range(steps):
            name, _, properties = TOOLS[step % len(TOOLS)]
            call_id = f"call_{step:04d}"
            arguments = {
                k: (step if v in ("number", "integer") else f"{k}-{step}")
                for k, v in properties.items()
            }
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }
                    ],
                }
            )
            result = {
                "ok": True,
                "step": step,
                "rows": [rng.choice(english)[:160] for _ in range(3)],
            }
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        out.append({"role": "assistant", "content": "Booked. The ticket is filed."})
        out.append({"role": "user", "content": "Thanks. Summarise what you did."})
        return out

    cases = [
        (
            "one-turn",
            [
                {"role": "system", "content": system},
                {"role": "user", "content": "Summarise Rust traits in two sentences."},
            ],
            None,
        ),
        ("10-turns", [{"role": "system", "content": system}, *turns(9, english, 900)], None),
        (
            "100-turns-multilingual",
            [{"role": "system", "content": system}, *turns(99, mixed, 1200)],
            None,
        ),
        (
            "long-document",
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": "\n\n".join(rng.sample(english, 30))
                    + "\n\nSummarise the documents above.",
                },
            ],
            None,
        ),
        ("tools-8-agent-12-steps", [{"role": "system", "content": system}, *agent(12)], tools),
        (
            "tools-8-one-turn",
            [
                {"role": "system", "content": system},
                {"role": "user", "content": "What is the weather in Lisbon?"},
            ],
            tools,
        ),
    ]
    with args.out.open("w", encoding="utf-8") as handle:
        for name, messages, case_tools in cases:
            handle.write(
                json.dumps(
                    {"name": name, "messages": messages, "tools": case_tools}, ensure_ascii=False
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
