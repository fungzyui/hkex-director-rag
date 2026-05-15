from __future__ import annotations

import json
import os
import time
from pathlib import Path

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
)


def _indices_present() -> bool:
    return (
        settings.db_path.exists()
        and settings.bm25_path.exists()
        and settings.faiss_path.exists()
    )


@st.cache_resource(show_spinner="Loading indices...")
def get_pipeline(api_key: str, model: str) -> RAGPipeline:
    return RAGPipeline(api_key=api_key, model=model)


@st.cache_resource(show_spinner="Loading hybrid index...")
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
        by_status = con.execute(
            "SELECT listing_status, COUNT(*) AS c FROM directors GROUP BY 1"
        ).fetch_df()
        by_capacity = con.execute(
            "SELECT capacity, COUNT(*) AS c FROM directors GROUP BY 1 ORDER BY c DESC"
        ).fetch_df()
        by_industry = con.execute(
            "SELECT industry, COUNT(*) AS c FROM directors "
            "WHERE industry IS NOT NULL GROUP BY 1 ORDER BY c DESC"
        ).fetch_df()
    finally:
        con.close()
    return {
        "total_rows": total,
        "companies": companies,
        "directors": directors,
        "by_status": by_status,
        "by_capacity": by_capacity,
        "by_industry": by_industry,
    }


# ---------- Sidebar ----------
with st.sidebar:
    st.header("HKEX Director RAG")
    st.caption("Hybrid SQL + BM25 + dense semantic retrieval with OpenRouter LLM routing.")

    indices_ok = _indices_present()
    if indices_ok:
        st.success("Indices ready")
    else:
        st.error("Indices not built")
        st.code("python build_index.py", language="bash")

    env_key = os.environ.get("OPENROUTER_API_KEY", "")
    api_key = st.text_input(
        "OpenRouter API key",
        value=env_key,
        type="password",
        help="Get one at openrouter.ai/keys. Set OPENROUTER_API_KEY env var to persist.",
    )
    model = st.selectbox(
        "Model (OpenRouter slug)",
        [
            "openai/gpt-oss-120b:free",
            "openai/gpt-oss-20b:free",
            "z-ai/glm-4.5-air:free",
            "deepseek/deepseek-chat-v3.1:free",
            "qwen/qwen3-coder:free",
        ],
        index=0,
        help="Free OpenRouter models. Tool-calling support varies by model; "
             "gpt-oss-120b is the most reliable in this list.",
    )

    st.divider()
    st.markdown("**Try asking:**")
    st.code(
        "Who are the current directors of stock code 700?\n"
        "How many independent non-executive directors are there per industry?\n"
        "List directors named LI Ka Shing.\n"
        "Which directors at Healthcare companies resigned in 2024?\n"
        "范明 is a director at which company?",
        language="text",
    )


# ---------- Main tabs ----------
tab_chat, tab_browse, tab_stats = st.tabs(["💬 Ask", "🔎 Browse", "📊 Stats"])


# ===== Chat tab =====
with tab_chat:
    if not indices_ok:
        st.warning("Build the indices first with `python build_index.py`.")
    elif not api_key:
        st.warning("Enter an Anthropic API key in the sidebar to use the chat.")
    else:
        if "history" not in st.session_state:
            st.session_state.history = []

        for turn in st.session_state.history:
            with st.chat_message(turn["role"]):
                st.markdown(turn["content"])
                if turn["role"] == "assistant" and turn.get("trace"):
                    with st.expander("🔧 Retrieval trace"):
                        for tc in turn["trace"]["tool_calls"]:
                            st.markdown(f"**{tc['name']}**")
                            st.json(tc.get("input", {}), expanded=False)
                            st.caption(json.dumps(tc.get("meta", {}), default=str))
                    if turn.get("cited_rows") is not None and len(turn["cited_rows"]):
                        with st.expander(f"📌 Cited rows ({len(turn['cited_rows'])})"):
                            st.dataframe(turn["cited_rows"], use_container_width=True)

        prompt = st.chat_input("Ask anything about the HKEX director list...")
        if prompt:
            st.session_state.history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    t0 = time.perf_counter()
                    pipe = get_pipeline(api_key, model)
                    try:
                        result = pipe.ask(prompt)
                    except Exception as e:
                        st.error(f"Error: {e}")
                        st.stop()
                    elapsed = time.perf_counter() - t0

                st.markdown(result.answer or "_(no answer)_")
                st.caption(
                    f"{len(result.trace.tool_calls)} tool calls · "
                    f"{elapsed:0.1f}s · stop: {result.trace.stop_reason}"
                )

                cited_df = pd.DataFrame()
                if result.cited_doc_ids:
                    cited_df = fetch_rows(result.cited_doc_ids)
                    with st.expander(f"📌 Cited rows ({len(cited_df)})"):
                        st.dataframe(cited_df, use_container_width=True)

                with st.expander("🔧 Retrieval trace"):
                    for tc in result.trace.tool_calls:
                        st.markdown(f"**{tc['name']}**")
                        st.json(tc.get("input", {}), expanded=False)
                        st.caption(json.dumps(tc.get("meta", {}), default=str))

                st.session_state.history.append({
                    "role": "assistant",
                    "content": result.answer or "_(no answer)_",
                    "trace": {
                        "tool_calls": result.trace.tool_calls,
                        "stop_reason": result.trace.stop_reason,
                    },
                    "cited_rows": cited_df,
                })


# ===== Browse tab =====
with tab_browse:
    if not indices_ok:
        st.warning("Build the indices first.")
    else:
        st.subheader("Filter the directors table")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            f_stock = st.text_input("Stock code")
        with col2:
            f_company = st.text_input("Company contains")
        with col3:
            f_director = st.text_input("Director contains")
        with col4:
            f_status = st.selectbox("Listing status", ["Any", "Current", "Delisted"])
        col5, col6, col7 = st.columns(3)
        with col5:
            f_capacity = st.selectbox(
                "Capacity",
                ["Any", "Executive Director", "Non Executive Director",
                 "Independent Non Executive Director", "Alternate Director",
                 "Chief Executive"],
            )
        with col6:
            f_currently_serving = st.selectbox(
                "Currently serving?", ["Any", "Yes", "No (resigned)"]
            )
        with col7:
            f_limit = st.number_input("Max rows", 10, 5000, 200, step=10)

        where = ["1=1"]
        params: list = []
        if f_stock.strip():
            where.append("stock_code = ?")
            try:
                params.append(int(f_stock.strip()))
            except ValueError:
                where[-1] = "0=1"  # invalid → no results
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
        if f_currently_serving == "Yes":
            where.append("resignation_date IS NULL")
        elif f_currently_serving == "No (resigned)":
            where.append("resignation_date IS NOT NULL")

        sql = (
            "SELECT doc_id, stock_code, company_en, company_cn, industry, "
            "listing_status, director_en, director_cn, capacity, position, "
            "appointment_date, resignation_date FROM directors WHERE "
            + " AND ".join(where)
            + " ORDER BY stock_code, appointment_date LIMIT ?"
        )
        params.append(int(f_limit))
        con = open_db()
        try:
            df = con.execute(sql, params).fetch_df()
        finally:
            con.close()
        st.caption(f"{len(df)} rows")
        st.dataframe(df, use_container_width=True, hide_index=True)


# ===== Stats tab =====
with tab_stats:
    if not indices_ok:
        st.warning("Build the indices first.")
    else:
        stats = dataset_stats()
        c1, c2, c3 = st.columns(3)
        c1.metric("Director-appointment rows", f"{stats['total_rows']:,}")
        c2.metric("Distinct companies", f"{stats['companies']:,}")
        c3.metric("Distinct directors (EN)", f"{stats['directors']:,}")

        st.subheader("By listing status")
        st.dataframe(stats["by_status"], hide_index=True)
        st.subheader("By capacity")
        st.dataframe(stats["by_capacity"], hide_index=True)
        st.subheader("By industry")
        st.dataframe(stats["by_industry"], hide_index=True)
