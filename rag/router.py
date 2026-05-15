from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from openai import OpenAI

from .config import settings
from .retrievers.hybrid import HybridIndex
from .retrievers.sql import SQLSafetyError, execute_sql
from .store import SCHEMA_DESCRIPTION, fetch_rows


SYSTEM_PROMPT = f"""\
You are a precise data-retrieval assistant for the HKEX `directors` dataset.
Each row is one director appointment at a Hong Kong-listed company.

You have THREE tools. Choose carefully:

1. `sql_query` — execute a read-only DuckDB SELECT/WITH query. USE THIS for:
   * Exact lookups by stock_code, exact company name, exact director name.
   * Counts, GROUP BY, aggregates, date filters, "how many", "list all".
   * Anything that has a clear filter expressible as SQL.

2. `hybrid_search` — BM25 + dense semantic search over a textual rendering of
   every row. USE THIS for:
   * Fuzzy name matching where spelling/transliteration may vary.
   * Conceptual or natural-language queries where the right SQL filter is not obvious.
   * Disambiguation when the user gives a partial name.

3. `fetch_rows` — fetch full rows by `doc_id` (returned by hybrid_search) when
   you need authoritative field values to cite.

Strategy:
- Prefer `sql_query` whenever the question maps cleanly to a filter.
- For ambiguous names, start with `hybrid_search` then narrow with `sql_query`.
- ALWAYS cite `doc_id`s for any specific row you reference in the final answer.
- If results are empty, say so honestly — do not invent records.
- Dates are real DATE values; use `appointment_date >= DATE '2024-01-01'`, etc.
- Use ILIKE for case-insensitive matching; wrap patterns with %.
- Resignation_date IS NULL means the director is currently serving.

{SCHEMA_DESCRIPTION}

Be concise. Final answers should be tight, factual, with a "Sources" line of
doc_id citations.
"""


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": (
                "Run a read-only DuckDB SQL query (SELECT or WITH only, single "
                "statement) against the `directors` table. Use for exact lookups, "
                "filters, aggregates, counts, and date ranges. Returns up to "
                f"{settings.sql_row_limit} rows as JSON."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "A single SELECT or WITH statement.",
                    }
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "hybrid_search",
            "description": (
                "BM25 + dense semantic search over all 73k director records. "
                "Returns the top-k matching rows with doc_id, passage text, and score. "
                "Use when SQL filters are not obvious, names are ambiguous, or "
                "for natural-language conceptual queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "minimum": 1, "maximum": 50},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_rows",
            "description": "Fetch full rows by their doc_id list (max 50).",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "maxItems": 50,
                    }
                },
                "required": ["doc_ids"],
            },
        },
    },
]


@dataclass
class RouterTrace:
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    final_text: str = ""
    cited_doc_ids: list[int] = field(default_factory=list)
    stop_reason: str = ""


def _df_to_json(df: pd.DataFrame, max_rows: int = 100) -> str:
    if len(df) > max_rows:
        df = df.head(max_rows)
        note = f"(showing {max_rows} of more rows)"
    else:
        note = ""
    payload = {
        "row_count": len(df),
        "columns": list(df.columns),
        "rows": json.loads(df.to_json(orient="records", date_format="iso")),
    }
    if note:
        payload["note"] = note
    return json.dumps(payload, ensure_ascii=False)


def _run_tool(name: str, args: dict, hybrid: HybridIndex) -> tuple[str, dict]:
    meta: dict[str, Any] = {}
    if name == "sql_query":
        try:
            res = execute_sql(args["sql"])
        except SQLSafetyError as e:
            return json.dumps({"error": str(e)}), {"error": str(e)}
        except Exception as e:
            return json.dumps({"error": f"SQL error: {e}"}), {"error": str(e)}
        meta = {"sql": res.sql, "row_count": len(res.rows), "truncated": res.truncated}
        body = _df_to_json(res.rows)
        if res.truncated:
            body = body[:-1] + ", \"truncated\": true}"
        return body, meta

    if name == "hybrid_search":
        q = args["query"]
        k = int(args.get("k", 15))
        hits = hybrid.search(q, k=k)
        if not hits:
            return json.dumps({"hits": []}), {"hit_count": 0}
        doc_ids = [d for d, _ in hits]
        df = fetch_rows(doc_ids)
        score_by_id = dict(hits)
        df["score"] = df["doc_id"].map(score_by_id)
        cols = ["doc_id", "score", "stock_code", "company_en", "director_en",
                "director_cn", "capacity", "position", "appointment_date",
                "resignation_date", "listing_status", "industry", "passage"]
        return _df_to_json(df[cols]), {"hit_count": len(df), "doc_ids": doc_ids}

    if name == "fetch_rows":
        ids = args["doc_ids"]
        df = fetch_rows(ids)
        return _df_to_json(df), {"fetched": len(df)}

    return json.dumps({"error": f"Unknown tool {name}"}), {"error": "unknown_tool"}


def _parse_arguments(raw: str | dict | None) -> dict:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Some open models emit slightly malformed JSON — strip trailing commas.
        cleaned = re.sub(r",\s*([}\]])", r"\1", raw)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return {"_raw": raw}


def _build_client(api_key: str | None) -> OpenAI:
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "Missing OpenRouter API key. Pass it in or set OPENROUTER_API_KEY."
        )
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=key,
        default_headers={
            "HTTP-Referer": settings.llm_referer,
            "X-Title": settings.llm_app_title,
        },
    )


def run_router(
    question: str,
    *,
    hybrid: HybridIndex | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> RouterTrace:
    if hybrid is None:
        hybrid = HybridIndex.load()
    client = _build_client(api_key)
    use_model = model or settings.llm_model

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace = RouterTrace()

    for _ in range(settings.router_max_turns):
        resp = client.chat.completions.create(
            model=use_model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=settings.router_max_tokens,
            temperature=0,
        )
        choice = resp.choices[0]
        msg = choice.message
        trace.stop_reason = choice.finish_reason or ""

        tool_calls = msg.tool_calls or []
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in tool_calls
            ]
        messages.append(assistant_msg)

        if not tool_calls:
            trace.final_text = (msg.content or "").strip()
            break

        for tc in tool_calls:
            args = _parse_arguments(tc.function.arguments)
            result_str, meta = _run_tool(tc.function.name, args, hybrid)
            trace.tool_calls.append(
                {"name": tc.function.name, "input": args, "meta": meta}
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                }
            )

    cited = re.findall(r"doc_id[:\s#=]*\s*(\d{1,6})", trace.final_text)
    trace.cited_doc_ids = sorted({int(c) for c in cited})
    return trace
