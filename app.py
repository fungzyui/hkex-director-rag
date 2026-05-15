from __future__ import annotations

import json
import os
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from rag.config import settings
from rag.pipeline import RAGPipeline
from rag.retrievers.hybrid import HybridIndex
from rag.store import fetch_rows, open_db


st.set_page_config(
    page_title="HKEX Director RAG",
    page_icon="📇",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 5rem; max-width: 1240px;}
      h1, h2, h3, h4 {letter-spacing: -0.02em;}

      /* ===== Hero card ===== */
      .hero {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 55%, #DB2777 100%);
        color: white;
        padding: 1.9rem 2.2rem 1.6rem;
        border-radius: 18px;
        margin-bottom: 1.6rem;
        box-shadow: 0 24px 60px -28px rgba(79, 70, 229, 0.55);
      }
      .hero .eyebrow {
        font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase;
        opacity: 0.88; font-weight: 600;
      }
      .hero h1 {
        color: white; font-size: 2.05rem; margin: 0.35rem 0 0.4rem;
        font-weight: 800; line-height: 1.15;
      }
      .hero p {
        color: rgba(255,255,255,0.92); font-size: 1.0rem;
        margin: 0; max-width: 760px;
      }
      .hero .pills {
        display: flex; flex-wrap: wrap; gap: 0.55rem; margin-top: 1.2rem;
      }
      .hero .pill {
        background: rgba(255,255,255,0.16);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(255,255,255,0.22);
        color: white; padding: 0.32rem 0.85rem;
        border-radius: 999px; font-size: 0.78rem; font-weight: 500;
      }

      /* ===== Metric cards ===== */
      [data-testid="stMetric"] {
        background: white;
        padding: 1.1rem 1.4rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      [data-testid="stMetricLabel"] {
        font-weight: 600; color: #64748B;
        text-transform: uppercase; font-size: 0.7rem;
        letter-spacing: 0.07em;
      }
      [data-testid="stMetricValue"] {
        font-size: 1.85rem; font-weight: 800; color: #1E293B;
      }

      /* ===== Suggestion chip buttons ===== */
      div.stButton > button {
        background: white;
        border: 1.4px solid #E2E8F0;
        color: #334155;
        border-radius: 999px;
        padding: 0.4rem 1rem;
        font-size: 0.83rem;
        font-weight: 500;
        transition: all 120ms ease;
        height: auto;
      }
      div.stButton > button:hover {
        border-color: #4F46E5;
        color: #4F46E5;
        background: #EEF2FF;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px -6px rgba(79, 70, 229, 0.4);
      }
      div.stButton > button:focus:not(:active) {
        border-color: #4F46E5; color: #4F46E5;
      }

      /* ===== Chat bubbles ===== */
      [data-testid="stChatMessage"] {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
      }

      /* ===== Tabs ===== */
      div[data-baseweb="tab-list"] {gap: 6px;}
      button[data-baseweb="tab"] {
        font-size: 0.95rem; font-weight: 600;
        padding: 0.55rem 1rem; border-radius: 10px 10px 0 0;
      }

      /* ===== Sidebar ===== */
      [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 100%);
        border-right: 1px solid #E2E8F0;
      }
      [data-testid="stSidebar"] h2 {font-size: 1.05rem;}
      [data-testid="stSidebar"] .stCaption,
      [data-testid="stSidebar"] small {color: #64748B;}

      /* ===== Dataframe ===== */
      [data-testid="stDataFrame"] {
        border-radius: 12px; overflow: hidden;
        border: 1px solid #E2E8F0;
      }

      /* ===== Section header ===== */
      .section-title {
        font-size: 0.78rem; letter-spacing: 0.12em;
        text-transform: uppercase; color: #64748B;
        font-weight: 700; margin: 0.4rem 0 0.7rem;
      }

      /* ===== Footer badge ===== */
      .footer {
        margin-top: 3rem; padding: 1rem 0;
        border-top: 1px solid #E2E8F0; color: #64748B;
        font-size: 0.83rem;
      }
      .footer a {color: #4F46E5; text-decoration: none; font-weight: 500;}
      .footer a:hover {text-decoration: underline;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- Helpers -----------------------------
def _indices_present() -> bool:
    return (
        settings.db_path.exists()
        and settings.bm25_path.exists()
        and settings.faiss_path.exists()
    )


@st.cache_resource(show_spinner="Loading retrieval indices…")
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


@st.cache_resource(show_spinner="Loading hybrid index…")
def get_hybrid() -> HybridIndex:
    return HybridIndex.load()


@st.cache_data(show_spinner=False)
def dataset_stats() -> dict:
    con = open_db()
    try:
        total = con.execute("SELECT COUNT(*) FROM directors").fetchone()[0]
        companies = con.execute(
            "SELECT COUNT(DISTINCT stock_code) FROM directors"
        ).fetchone()[0]
        directors = con.execute(
            "SELECT COUNT(DISTINCT director_en) FROM directors"
        ).fetchone()[0]
        currently = con.execute(
            "SELECT COUNT(*) FROM directors WHERE resignation_date IS NULL"
        ).fetchone()[0]
        by_status = con.execute(
            "SELECT listing_status AS status, COUNT(*) AS rows "
            "FROM directors GROUP BY 1 ORDER BY rows DESC"
        ).fetch_df()
        by_capacity = con.execute(
            "SELECT capacity, COUNT(*) AS rows FROM directors "
            "GROUP BY 1 ORDER BY rows DESC"
        ).fetch_df()
        by_industry = con.execute(
            "SELECT industry, COUNT(*) AS rows FROM directors "
            "WHERE industry IS NOT NULL GROUP BY 1 ORDER BY rows DESC"
        ).fetch_df()
        appointments_per_year = con.execute(
            "SELECT EXTRACT(YEAR FROM appointment_date)::INTEGER AS year, "
            "COUNT(*) AS rows FROM directors "
            "WHERE appointment_date IS NOT NULL "
            "GROUP BY 1 ORDER BY 1"
        ).fetch_df()
    finally:
        con.close()
    return {
        "total_rows": total,
        "companies": companies,
        "directors": directors,
        "currently_serving": currently,
        "by_status": by_status,
        "by_capacity": by_capacity,
        "by_industry": by_industry,
        "by_year": appointments_per_year,
    }


SUGGESTED = [
    "Who are the current directors of stock code 700?",
    "How many independent non-executive directors per industry?",
    "List directors of CK Hutchison Holdings Limited",
    "Who is 馬化騰 and which companies does he lead?",
    "Directors at Healthcare companies who resigned in 2024",
    "Top 10 companies by number of board members",
]


def render_hero(stats: dict | None) -> None:
    pills_html = ""
    if stats is not None:
        pills_html = (
            "<div class='pills'>"
            f"<span class='pill'>🗂️ {stats['total_rows']:,} appointments</span>"
            f"<span class='pill'>🏢 {stats['companies']:,} companies</span>"
            f"<span class='pill'>👥 {stats['directors']:,} directors</span>"
            f"<span class='pill'>✅ {stats['currently_serving']:,} currently serving</span>"
            "</div>"
        )
    st.markdown(
        f"""
        <div class='hero'>
          <div class='eyebrow'>HKEX Board Intelligence</div>
          <h1>Director RAG &nbsp;<span style='opacity:0.55;font-weight:600;'>·</span>
              <span style='font-weight:600;opacity:0.9;'>ask, browse, analyse</span></h1>
          <p>Hybrid SQL + BM25 + dense semantic retrieval over every directorship
          on the Hong Kong Stock Exchange — answered by an OpenAI-compatible LLM
          that picks the right retriever for the question.</p>
          {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_trace(tool_calls: list[dict]) -> None:
    if not tool_calls:
        st.caption("No retrieval tools were called.")
        return
    for i, tc in enumerate(tool_calls, 1):
        st.markdown(f"**{i}. `{tc['name']}`**")
        cols = st.columns([3, 2])
        with cols[0]:
            st.json(tc.get("input", {}), expanded=False)
        with cols[1]:
            st.json(tc.get("meta", {}), expanded=False)


# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.markdown(
        "<h2 style='margin-bottom:0.2rem;'>📇 Director RAG</h2>"
        "<div style='color:#64748B; font-size:0.85rem; margin-bottom:1.2rem;'>"
        "HKEX board-membership intelligence</div>",
        unsafe_allow_html=True,
    )

    indices_ok = _indices_present()
    api_ok = bool(os.environ.get("OPENROUTER_API_KEY"))

    st.markdown("<div class='section-title'>System status</div>",
                unsafe_allow_html=True)
    if indices_ok:
        st.success(f"Indices ready · {settings.embedding_model.split('/')[-1]}")
    else:
        st.error("Indices missing — run `python build_index.py`")
    if api_ok:
        st.success(f"LLM ready · {settings.llm_model}")
    else:
        st.warning("LLM key not configured — Chat tab disabled")

    st.markdown("<div class='section-title' style='margin-top:1.6rem;'>"
                "Try asking</div>", unsafe_allow_html=True)
    for q in SUGGESTED[:4]:
        if st.button(q, key=f"sb_{q}", use_container_width=True):
            st.session_state["pending_question"] = q
            st.session_state["active_tab"] = 0

    st.markdown(
        "<div class='footer' style='margin-top:2rem;'>"
        "Built with <a href='https://streamlit.io'>Streamlit</a>, "
        "<a href='https://duckdb.org'>DuckDB</a>, "
        "<a href='https://faiss.ai'>FAISS</a> and "
        "<a href='https://openrouter.ai'>OpenRouter</a>.<br/>"
        "<a href='https://github.com/fungzyui/hkex-director-rag'>"
        "View source on GitHub →</a>"
        "</div>",
        unsafe_allow_html=True,
    )


# ----------------------------- Main -----------------------------
stats = dataset_stats() if indices_ok else None
render_hero(stats)

tab_chat, tab_browse, tab_stats = st.tabs(
    ["💬  Ask", "🔎  Browse", "📊  Stats"]
)


# ===== Ask tab =====
with tab_chat:
    if not indices_ok:
        st.warning("Build the retrieval indices first: `python build_index.py`.")
    elif not api_ok:
        st.error(
            "The chat backend isn't configured. "
            "Set `OPENROUTER_API_KEY` in the environment (or as a Space secret) "
            "to enable this tab."
        )
    else:
        if "history" not in st.session_state:
            st.session_state["history"] = []

        st.markdown("<div class='section-title'>Suggested questions</div>",
                    unsafe_allow_html=True)
        chip_cols = st.columns(3)
        for i, q in enumerate(SUGGESTED):
            with chip_cols[i % 3]:
                if st.button(q, key=f"chip_{i}", use_container_width=True):
                    st.session_state["pending_question"] = q

        st.divider()

        for turn in st.session_state["history"]:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
                if turn["role"] == "assistant":
                    if turn.get("meta"):
                        st.caption(turn["meta"])
                    if turn.get("cited_rows") is not None and len(turn["cited_rows"]):
                        with st.expander(
                            f"📌 Cited rows ({len(turn['cited_rows'])})"
                        ):
                            st.dataframe(
                                turn["cited_rows"],
                                use_container_width=True,
                                hide_index=True,
                            )
                    if turn.get("trace"):
                        with st.expander("🔧 Retrieval trace"):
                            render_trace(turn["trace"])

        prompt = st.chat_input("Ask anything about HKEX directors…")
        if not prompt and st.session_state.get("pending_question"):
            prompt = st.session_state.pop("pending_question")

        if prompt:
            st.session_state["history"].append(
                {"role": "user", "content": prompt}
            )
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Routing through SQL / BM25 / dense retrievers…"):
                    t0 = time.perf_counter()
                    try:
                        result = get_pipeline().ask(prompt)
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.stop()
                    elapsed = time.perf_counter() - t0

                st.markdown(result.answer or "_(no answer)_")
                meta_line = (
                    f"✓ {len(result.trace.tool_calls)} tool call"
                    f"{'s' if len(result.trace.tool_calls) != 1 else ''} · "
                    f"{elapsed:0.1f}s · "
                    f"{settings.llm_model.split('/')[-1]}"
                )
                st.caption(meta_line)

                cited_df = pd.DataFrame()
                if result.cited_doc_ids:
                    cited_df = fetch_rows(result.cited_doc_ids)
                    with st.expander(
                        f"📌 Cited rows ({len(cited_df)})", expanded=False
                    ):
                        st.dataframe(
                            cited_df, use_container_width=True, hide_index=True
                        )
                with st.expander("🔧 Retrieval trace", expanded=False):
                    render_trace(result.trace.tool_calls)

                st.session_state["history"].append({
                    "role": "assistant",
                    "content": result.answer or "_(no answer)_",
                    "meta": meta_line,
                    "trace": result.trace.tool_calls,
                    "cited_rows": cited_df,
                })

            st.rerun()


# ===== Browse tab =====
with tab_browse:
    if not indices_ok:
        st.warning("Build the retrieval indices first.")
    else:
        st.markdown("<div class='section-title'>Filters</div>",
                    unsafe_allow_html=True)

        row1 = st.columns([1.2, 2, 2, 1.4])
        f_stock = row1[0].text_input("Stock code", placeholder="e.g. 700")
        f_company = row1[1].text_input("Company contains",
                                       placeholder="e.g. Tencent / 騰訊")
        f_director = row1[2].text_input("Director contains",
                                        placeholder="e.g. LI Ka Shing / 李嘉誠")
        f_status = row1[3].selectbox("Status", ["Any", "Current", "Delisted"])

        row2 = st.columns([2.2, 1.6, 1, 1])
        f_capacity = row2[0].selectbox(
            "Capacity",
            ["Any", "Executive Director", "Non Executive Director",
             "Independent Non Executive Director",
             "Independent Non Executive Director - A/F",
             "Alternate Director", "Chief Executive"],
        )
        f_serving = row2[1].selectbox(
            "Currently serving?", ["Any", "Yes", "No (resigned)"]
        )
        f_limit = row2[2].number_input("Max rows", 10, 5000, 200, step=10)

        where = ["1=1"]
        params: list = []
        if f_stock.strip():
            where.append("stock_code = ?")
            try:
                params.append(int(f_stock.strip()))
            except ValueError:
                where[-1] = "0=1"
        if f_company.strip():
            where.append("(company_en ILIKE ? OR company_cn ILIKE ?)")
            params.extend([f"%{f_company.strip()}%"] * 2)
        if f_director.strip():
            where.append("(director_en ILIKE ? OR director_cn ILIKE ?)")
            params.extend([f"%{f_director.strip()}%"] * 2)
        if f_status != "Any":
            where.append("listing_status = ?")
            params.append(f_status)
        if f_capacity != "Any":
            where.append("capacity = ?")
            params.append(f_capacity)
        if f_serving == "Yes":
            where.append("resignation_date IS NULL")
        elif f_serving == "No (resigned)":
            where.append("resignation_date IS NOT NULL")

        con = open_db()
        try:
            total_match = con.execute(
                "SELECT COUNT(*) FROM directors WHERE " + " AND ".join(where),
                params,
            ).fetchone()[0]
            df = con.execute(
                "SELECT doc_id, stock_code, company_en, company_cn, industry, "
                "listing_status, director_en, director_cn, capacity, position, "
                "appointment_date, resignation_date FROM directors WHERE "
                + " AND ".join(where)
                + " ORDER BY stock_code, appointment_date LIMIT ?",
                params + [int(f_limit)],
            ).fetch_df()
        finally:
            con.close()

        meta_cols = st.columns([1, 1, 6])
        meta_cols[0].metric("Matches", f"{total_match:,}")
        meta_cols[1].metric("Showing", f"{len(df):,}")
        if total_match > len(df):
            meta_cols[2].info(
                f"Showing first {len(df):,} of {total_match:,} — "
                "raise *Max rows* to see more."
            )

        st.dataframe(
            df, use_container_width=True, hide_index=True, height=560
        )


# ===== Stats tab =====
with tab_stats:
    if not indices_ok:
        st.warning("Build the retrieval indices first.")
    else:
        st.markdown("<div class='section-title'>Dataset overview</div>",
                    unsafe_allow_html=True)
        m = st.columns(4)
        m[0].metric("Appointment rows", f"{stats['total_rows']:,}")
        m[1].metric("Distinct companies", f"{stats['companies']:,}")
        m[2].metric("Distinct directors", f"{stats['directors']:,}")
        m[3].metric("Currently serving", f"{stats['currently_serving']:,}")

        st.markdown(
            "<div class='section-title' style='margin-top:1.6rem;'>"
            "By director capacity</div>",
            unsafe_allow_html=True,
        )
        capacity_chart = (
            alt.Chart(stats["by_capacity"])
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                x=alt.X("rows:Q", title="Appointments"),
                y=alt.Y("capacity:N", sort="-x", title=None),
                color=alt.Color(
                    "rows:Q",
                    scale=alt.Scale(scheme="purples"),
                    legend=None,
                ),
                tooltip=["capacity", "rows"],
            )
            .properties(height=240)
        )
        st.altair_chart(capacity_chart, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                "<div class='section-title'>By industry</div>",
                unsafe_allow_html=True,
            )
            industry_chart = (
                alt.Chart(stats["by_industry"])
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    x=alt.X("rows:Q", title="Appointments"),
                    y=alt.Y("industry:N", sort="-x", title=None),
                    color=alt.Color(
                        "rows:Q",
                        scale=alt.Scale(scheme="blues"),
                        legend=None,
                    ),
                    tooltip=["industry", "rows"],
                )
                .properties(height=360)
            )
            st.altair_chart(industry_chart, use_container_width=True)
        with col_b:
            st.markdown(
                "<div class='section-title'>By listing status</div>",
                unsafe_allow_html=True,
            )
            status_chart = (
                alt.Chart(stats["by_status"])
                .mark_arc(innerRadius=70, cornerRadius=4)
                .encode(
                    theta="rows:Q",
                    color=alt.Color(
                        "status:N",
                        scale=alt.Scale(
                            domain=["Current", "Delisted"],
                            range=["#4F46E5", "#94A3B8"],
                        ),
                        legend=alt.Legend(title=None, orient="bottom"),
                    ),
                    tooltip=["status", "rows"],
                )
                .properties(height=320)
            )
            st.altair_chart(status_chart, use_container_width=True)

            st.markdown(
                "<div class='section-title' style='margin-top:1rem;'>"
                "Appointments per year (last 20)</div>",
                unsafe_allow_html=True,
            )
            recent = stats["by_year"].tail(20)
            year_chart = (
                alt.Chart(recent)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("year:O", title=None),
                    y=alt.Y("rows:Q", title=None),
                    color=alt.value("#7C3AED"),
                    tooltip=["year", "rows"],
                )
                .properties(height=180)
            )
            st.altair_chart(year_chart, use_container_width=True)


st.markdown(
    "<div class='footer'>"
    "📇 <b>HKEX Director RAG</b> · MIT licensed · "
    "<a href='https://github.com/fungzyui/hkex-director-rag'>GitHub</a> · "
    "<a href='https://huggingface.co/spaces/fungzyui/hkex-director-rag'>"
    "Hugging Face Space</a>"
    "</div>",
    unsafe_allow_html=True,
)
