from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd

from .config import settings


COLUMN_MAP = {
    "Stock Code": "stock_code",
    "Listed Company's English Name": "company_en",
    "Listed Company's Chinese Name": "company_cn",
    "Industry": "industry",
    "Listing Status": "listing_status",
    "Director's English Name": "director_en",
    "Director's Chinese Name": "director_cn",
    "Capacity": "capacity",
    "Position": "position",
    "Appointment Date (yyyy-mm-dd)": "appointment_date",
    "Resignation Date (yyyy-mm-dd)": "resignation_date",
}

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS directors (
    doc_id           INTEGER PRIMARY KEY,
    stock_code       INTEGER,
    company_en       VARCHAR,
    company_cn       VARCHAR,
    industry         VARCHAR,
    listing_status   VARCHAR,
    director_en      VARCHAR,
    director_cn      VARCHAR,
    capacity         VARCHAR,
    position         VARCHAR,
    appointment_date DATE,
    resignation_date DATE,
    passage          VARCHAR
);
"""


SCHEMA_DESCRIPTION = """\
Table `directors` (one row per director appointment at an HKEX-listed company):
  doc_id           INTEGER  -- unique row id, returned as citation
  stock_code       INTEGER  -- HKEX stock code, e.g. 700, 2656
  company_en       VARCHAR  -- listed company English name
  company_cn       VARCHAR  -- listed company Chinese name
  industry         VARCHAR  -- one of: Financials, Healthcare, Information Technology,
                              Consumer Discretionary, Consumer Staples, Industrials,
                              Energy, Materials, Utilities, Real Estate,
                              Communication Services, Conglomerates (may be NULL)
  listing_status   VARCHAR  -- 'Current' or 'Delisted'
  director_en      VARCHAR  -- director's English name (often surname uppercased, e.g. 'FAN Ming')
  director_cn      VARCHAR  -- director's Chinese name
  capacity         VARCHAR  -- one of: 'Executive Director', 'Non Executive Director',
                              'Independent Non Executive Director',
                              'Independent Non Executive Director - A/F',
                              'Alternate Director', 'Chief Executive'
  position         VARCHAR  -- additional role(s) within the board, e.g. 'Chairman',
                              'Chairman, CEO', 'Vice Chairman'. Often NULL.
  appointment_date DATE     -- when the director was appointed
  resignation_date DATE     -- when the director resigned. NULL means still serving.
"""


def open_db(path: Path | None = None, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    p = path or settings.db_path
    return duckdb.connect(str(p), read_only=read_only)


def load_dataframe() -> pd.DataFrame:
    df = pd.read_excel(settings.excel_path, sheet_name=settings.excel_sheet)
    df = df.rename(columns=COLUMN_MAP)
    df["stock_code"] = pd.to_numeric(df["stock_code"], errors="coerce").astype("Int64")
    for col in ("appointment_date", "resignation_date"):
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
    for col in ("company_en", "company_cn", "industry", "listing_status",
                "director_en", "director_cn", "capacity", "position"):
        df[col] = df[col].astype("string").where(df[col].notna(), None)
    df.insert(0, "doc_id", range(len(df)))
    df["passage"] = [_render_passage(r) for r in df.to_dict("records")]
    return df


def _render_passage(r: dict) -> str:
    parts: list[str] = []
    name_en = r.get("director_en") or ""
    name_cn = r.get("director_cn") or ""
    name = f"{name_en} ({name_cn})" if name_cn else name_en
    parts.append(f"Director: {name}.")

    capacity = r.get("capacity") or "Director"
    parts.append(f"Capacity: {capacity}.")
    if r.get("position"):
        parts.append(f"Position: {r['position']}.")

    co_en = r.get("company_en") or ""
    co_cn = r.get("company_cn") or ""
    company = f"{co_en} ({co_cn})" if co_cn else co_en
    parts.append(f"Company: {company}, Stock Code {r.get('stock_code')}.")

    if r.get("industry"):
        parts.append(f"Industry: {r['industry']}.")
    parts.append(f"Listing status: {r.get('listing_status') or 'Unknown'}.")

    app = r.get("appointment_date")
    res = r.get("resignation_date")
    if app:
        parts.append(f"Appointed {app}.")
    if res:
        parts.append(f"Resigned {res}.")
    else:
        parts.append("Currently serving.")
    return " ".join(parts)


def write_dataframe(df: pd.DataFrame, db_path: Path | None = None) -> None:
    p = db_path or settings.db_path
    if p.exists():
        p.unlink()
    con = duckdb.connect(str(p))
    con.execute(SCHEMA_SQL)
    con.register("df_in", df)
    con.execute("INSERT INTO directors SELECT * FROM df_in")
    con.execute("CREATE INDEX idx_stock ON directors(stock_code)")
    con.execute("CREATE INDEX idx_director_en ON directors(director_en)")
    con.execute("CREATE INDEX idx_company_en ON directors(company_en)")
    con.execute("CREATE INDEX idx_appt ON directors(appointment_date)")
    con.execute("CREATE INDEX idx_resign ON directors(resignation_date)")
    con.close()


def fetch_rows(doc_ids: Iterable[int]) -> pd.DataFrame:
    ids = list(dict.fromkeys(int(i) for i in doc_ids))
    if not ids:
        return pd.DataFrame()
    con = open_db()
    placeholders = ",".join("?" for _ in ids)
    df = con.execute(
        f"SELECT * FROM directors WHERE doc_id IN ({placeholders})",
        ids,
    ).fetch_df()
    con.close()
    df["__order"] = df["doc_id"].map({d: i for i, d in enumerate(ids)})
    return df.sort_values("__order").drop(columns="__order").reset_index(drop=True)
