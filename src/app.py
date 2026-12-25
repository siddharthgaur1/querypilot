"""
QueryPilot v2 - Streamlit UI
Chat with your database in plain English.

Enhancements over v1:
  - Multi-database switcher in sidebar
  - Query history panel (persistent across sessions)
  - EXPLAIN QUERY PLAN toggle
  - Configurable row limit slider
  - Auto-chart with more chart types (line, scatter, pie)
  - Export to CSV and JSON
  - Elapsed time display
  - Syntax-highlighted SQL with copy button (st.code)
  - Dark/light mode respect via Streamlit theming
  - Schema-aware RAG: retrieved schema chunks + similar-past-query few-shot
    examples shown per query, with a retrieval-confidence indicator

Run:
    streamlit run src/app.py
"""

import json
import runpy
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import (
    _USE_ANTHROPIC,
    DEFAULT_DB,
    LLM_MODEL_OLLAMA,
    ask,
    get_schema,
    has_llm_backend,
    list_databases,
    load_history,
    run_sql,
)

st.set_page_config(page_title="QueryPilot", page_icon=":material/database_search:", layout="wide")

# On a fresh deployment the demo DB is not in git (*.db is gitignored). Build it
# once from the committed generator so the app has real data to query on boot.
if not DEFAULT_DB.exists():
    setup = Path(__file__).resolve().parent.parent / "scripts" / "setup_db.py"
    if setup.exists():
        try:
            runpy.run_path(str(setup), run_name="__main__")
        except SystemExit:
            pass

# No API key and no local Ollama? Fall back to a demo that runs committed example
# queries live. The SQL is human-authored (labelled as such), but execution,
# results and charts are all real — nothing is a canned screenshot.
DEMO_MODE = not has_llm_backend()
EXAMPLES_FILE = DEFAULT_DB.parent / "examples.json"


@st.cache_data
def _load_examples() -> list[dict]:
    if EXAMPLES_FILE.exists():
        return json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))
    return []


# ── Helpers ───────────────────────────────────────────────────────
def _render_chart(df: pd.DataFrame, key: str):
    """Auto-chart heuristics with Plotly — more types than v1."""
    if df.empty or len(df.columns) < 2:
        return

    numeric_cols = df.select_dtypes("number").columns.tolist()
    text_cols = [c for c in df.columns if c not in numeric_cols]

    if not numeric_cols:
        return

    with st.expander(":material/bar_chart: Chart", expanded=len(df) <= 50):
        chart_type = st.selectbox(
            "Chart type",
            ["Bar", "Line", "Pie", "Scatter"],
            key=f"ctype_{key}",
        )
        x_col = st.selectbox("X axis", df.columns.tolist(), key=f"x_{key}",
                              index=df.columns.get_loc(text_cols[0]) if text_cols else 0)
        y_col = st.selectbox("Y axis", numeric_cols, key=f"y_{key}")

        if chart_type == "Bar":
            fig = px.bar(df, x=x_col, y=y_col)
        elif chart_type == "Line":
            fig = px.line(df, x=x_col, y=y_col, markers=True)
        elif chart_type == "Pie":
            fig = px.pie(df, names=x_col, values=y_col)
        else:
            fig = px.scatter(df, x=x_col, y=y_col)

        fig.update_layout(margin={"t": 20, "b": 10}, height=320)
        st.plotly_chart(fig, use_container_width=True)


_CONFIDENCE_BADGE = {"high": ":green[●]", "medium": ":yellow[●]", "low": ":red[●]"}


def _render_rag_context(entry: dict):
    """RAG transparency: what schema chunks and past-query examples fed the
    prompt for this answer, plus a confidence indicator from the chunk count.
    Absent for demo-mode SQL (human-authored, no LLM/RAG in the loop)."""
    if entry.get("used_rag_fallback") and not entry.get("retrieved_chunks"):
        st.caption("Full schema used (RAG retrieval unavailable or empty for this database)")
        return
    if "rag_confidence" not in entry:
        return  # demo mode: no LLM call, nothing to show

    chunks = entry.get("retrieved_chunks", [])
    few_shot = entry.get("few_shot_examples", [])
    confidence = entry.get("rag_confidence", "low")
    badge = _CONFIDENCE_BADGE.get(confidence, ":red[●]")
    st.caption(f"{badge} Retrieval confidence: **{confidence}** ({len(chunks)} schema chunks matched)")

    with st.expander(f":material/search: Retrieved context ({len(chunks)} chunks)"):
        if not chunks:
            st.caption("No schema chunks retrieved.")
        for c in chunks:
            meta = c.get("metadata", {})
            st.markdown(f"**[{meta.get('chunk_type', '?')}] {meta.get('table_name', '?')}**")
            st.code(c.get("text", ""), language="text")

    with st.expander(f":material/history: Similar past queries ({len(few_shot)})"):
        if not few_shot:
            st.caption("No similar past queries yet — the history store fills in as you ask more.")
        for ex in few_shot:
            st.markdown(f"*{ex['question']}*  (similarity {ex['similarity']:.2f})")
            st.code(ex["sql"], language="sql")


def _render_export(df: pd.DataFrame, key: str):
    """Export buttons: CSV and JSON."""
    c1, c2 = st.columns(2)
    c1.download_button(
        ":material/download: CSV",
        df.to_csv(index=False).encode(),
        file_name="result.csv",
        mime="text/csv",
        key=f"csv_{key}",
    )
    c2.download_button(
        ":material/download: JSON",
        df.to_json(orient="records", indent=2).encode(),
        file_name="result.json",
        mime="application/json",
        key=f"json_{key}",
    )


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("QueryPilot")

    # Multi-DB switcher
    all_dbs = list_databases()
    if all_dbs:
        db_labels = {db.name: db for db in all_dbs}
        chosen_label = st.selectbox("Database", list(db_labels.keys()),
                                    index=list(db_labels.keys()).index(DEFAULT_DB.name)
                                    if DEFAULT_DB.name in db_labels else 0)
        active_db = db_labels[chosen_label]
    else:
        active_db = DEFAULT_DB
        st.warning("No databases found. Run `python scripts/setup_db.py`.")

    st.divider()

    # Settings
    st.markdown("**Settings**")
    max_rows = st.slider("Max rows returned", 50, 1000, 500, step=50)
    include_explain = st.checkbox("Show query plan (EXPLAIN)", value=False)
    summarise = st.checkbox("Generate AI summary", value=True)

    st.divider()

    backend = "Anthropic Claude" if _USE_ANTHROPIC else f"Ollama ({LLM_MODEL_OLLAMA})"
    st.markdown(f"**LLM:** {backend}")

    if not DEMO_MODE:
        st.markdown("""
    **Try asking**
    - Show all customers with 3+ failed transactions in the last 30 days
    - Top 5 merchants by total transaction value this year
    - Monthly transaction volume trend
    - Which city has the highest failure rate?
    - Fraud-risk customers: high risk segment with UPI failures
    - Compare average transaction value by payment method
    """)

    st.divider()
    with st.expander(":material/schema: Database schema"):
        if active_db.exists():
            st.code(get_schema(active_db), language="sql")
        else:
            st.warning("Database not found.")

    st.divider()
    if st.button(":material/delete: Clear chat"):
        st.session_state.history = []
        st.rerun()

# ── Header ────────────────────────────────────────────────────────
st.title("Ask your database a question")
st.markdown("QueryPilot writes the SQL and runs it on a read-only connection, so a query can never change your data.")

if DEMO_MODE:
    st.caption(
        ":material/science: **Demo mode**: no LLM is connected, so pick an example. Its SQL is pre-written, but it "
        "runs live and the results are real. Add an `ANTHROPIC_API_KEY` or run Ollama to ask your own questions."
    )

if not active_db.exists():
    st.error(f"Database `{active_db.name}` not found. Run `python scripts/setup_db.py` first.")
    st.stop()

# ── Tabs: Chat | Query History ────────────────────────────────────
tab_chat, tab_history = st.tabs([":material/chat: Ask", ":material/history: History"])

# ── Chat Tab ──────────────────────────────────────────────────────
with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []

    # Render past messages
    for item in st.session_state.history:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(item["question"])
        with st.chat_message("assistant", avatar=":material/database:"):
            if item.get("corrected"):
                st.caption("Auto-corrected")
            if item.get("summary"):
                st.markdown(f"**{item['summary']}**")
            st.code(item["sql"], language="sql")
            if item.get("explain_plan"):
                with st.expander(":material/account_tree: Query plan"):
                    st.code(item["explain_plan"])
            _render_rag_context(item)
            if item.get("error"):
                st.error(item["error"])
            elif item.get("df") is not None:
                df = item["df"]
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(f"{len(df)} rows · {item.get('ms', 0)} ms")
                _render_chart(df, key=f"chart_{item.get('_idx', 0)}")
                _render_export(df, key=f"exp_{item.get('_idx', 0)}")

    # Input. In demo mode the user picks a pre-written example instead of typing,
    # since there is no backend to translate free text. Both paths run the SQL
    # through the identical safety + execution code below.
    question = None
    demo_sql = None
    if DEMO_MODE:
        examples = _load_examples()
        labels = [e["question"] for e in examples]
        # the first example runs on load, so a visitor sees a result before clicking anything
        picked = st.pills("Example questions", labels, default=labels[0] if labels else None, key="demo_pick")
        if picked and picked != st.session_state.get("last_demo"):
            st.session_state.last_demo = picked
            question = picked
            demo_sql = next(e["sql"] for e in examples if e["question"] == picked)
    else:
        question = st.chat_input("e.g. Top 10 merchants by failed transaction rate")

    if question:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)

        with st.chat_message("assistant", avatar=":material/database:"):
            with st.spinner("Querying…"):
                if demo_sql is not None:
                    result = run_sql(demo_sql, db_path=active_db, max_rows=max_rows)
                    result.question = question
                else:
                    result = ask(
                        question,
                        summarise=summarise,
                        db_path=active_db,
                        max_rows=max_rows,
                        include_explain=include_explain,
                    )

            entry = {
                "question": question,
                "sql": result.sql,
                "corrected": result.corrected,
                "ms": result.execution_ms,
                "_idx": len(st.session_state.history),
            }
            if demo_sql is None:
                # RAG context only applies to the real LLM path — demo mode runs
                # human-authored SQL with no prompt/retrieval involved.
                entry["retrieved_chunks"] = result.retrieved_chunks
                entry["few_shot_examples"] = result.few_shot_examples
                entry["rag_confidence"] = result.rag_confidence
                entry["used_rag_fallback"] = result.used_rag_fallback

            if result.corrected:
                st.caption("First attempt failed — auto-corrected")

            if result.summary:
                st.markdown(f"**{result.summary}**")
                entry["summary"] = result.summary

            st.code(result.sql, language="sql")

            if result.explain_plan:
                with st.expander(":material/account_tree: Query plan"):
                    st.code(result.explain_plan)
                entry["explain_plan"] = result.explain_plan

            _render_rag_context(entry)

            if result.error:
                st.error(f"Query failed: {result.error}")
                entry["error"] = result.error
                entry["df"] = None
            else:
                df = pd.DataFrame(result.rows, columns=result.columns)
                entry["df"] = df
                st.dataframe(df, use_container_width=True, hide_index=True)
                st.caption(f"{len(df)} rows · {result.execution_ms} ms")
                _render_chart(df, key=f"newchart_{len(st.session_state.history)}")
                _render_export(df, key=f"newexp_{len(st.session_state.history)}")

            st.session_state.history.append(entry)

# ── History Tab ───────────────────────────────────────────────────
with tab_history:
    st.subheader("Past queries")
    hist = load_history()
    if not hist:
        st.info("No queries yet.")
    else:
        df_hist = pd.DataFrame(hist[::-1])  # newest first
        df_hist["success"] = df_hist["error"].apply(lambda e: not e)
        df_hist = df_hist[["ts", "question", "sql", "success", "rows", "execution_ms", "error", "corrected", "db"]]
        df_hist.columns = ["Timestamp", "Question", "SQL", "Success", "Rows", "Time (ms)", "Error", "Corrected", "DB"]
        df_hist["Error"] = df_hist["Error"].fillna("—")
        st.dataframe(df_hist, use_container_width=True, hide_index=True)

        st.download_button(
            ":material/download: Download history",
            json.dumps(hist, indent=2).encode(),
            file_name="query_history.json",
            mime="application/json",
        )
