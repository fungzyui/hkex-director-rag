from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

from ..config import settings
from ..store import open_db


_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|"
    r"set|install|load|export|import|truncate|replace|grant|revoke|vacuum)\b",
    re.IGNORECASE,
)


class SQLSafetyError(ValueError):
    pass


@dataclass
class SQLResult:
    sql: str
    rows: pd.DataFrame
    truncated: bool


def execute_sql(sql: str) -> SQLResult:
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise SQLSafetyError("Empty SQL.")
    if ";" in cleaned:
        raise SQLSafetyError("Multiple statements are not allowed.")
    if _FORBIDDEN.search(cleaned):
        raise SQLSafetyError(
            "Only read-only SELECT/WITH queries are allowed."
        )
    lowered = cleaned.lower().lstrip("(")
    if not (lowered.startswith("select") or lowered.startswith("with")):
        raise SQLSafetyError("Query must start with SELECT or WITH.")

    con = open_db(read_only=True)
    try:
        df = con.execute(cleaned).fetch_df()
    finally:
        con.close()

    truncated = False
    if len(df) > settings.sql_row_limit:
        df = df.head(settings.sql_row_limit)
        truncated = True
    return SQLResult(sql=cleaned, rows=df, truncated=truncated)
