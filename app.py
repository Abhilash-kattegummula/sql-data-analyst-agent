import io
from pathlib import Path
import pandas as pd
import streamlit as st
import agent
import db

BASE = Path(__file__).parent
DEFAULT_CSV = BASE / "sample_sales.csv"

st.set_page_config(page_title="SQL & CSV Data Analyst Agent", page_icon="📊", layout="wide")
st.title("📊 SQL & CSV Data Analyst Agent")


def render_artifacts(artifacts: list[dict]) -> None:
    """Display captured SQL queries, tables, and charts inside a chat message."""
    for art in artifacts:
        with st.expander("View Generated SQL", expanded=False):
            st.code(art["sql"], language="sql")

        if art["kind"] == "table":
            st.dataframe(art["df"], use_container_width=True, hide_index=True)

        elif art["kind"] == "chart":
            st.subheader(art["title"])
            df: pd.DataFrame = art["df"]
            x_col, y_col = art["x"], art["y"]
            chart_type = art["chart_type"]

            if chart_type == "line":
                st.line_chart(df, x=x_col, y=y_col)
            elif chart_type == "area":
                st.area_chart(df, x=x_col, y=y_col)
            else:
                st.bar_chart(df, x=x_col, y=y_col)


# ---------- Sidebar: Data Source & Schema ----------
st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])

if uploaded is not None:
    dataset_key = f"upload:{uploaded.name}:{uploaded.size}"
    con = db.load_csv_to_duckdb(io.BytesIO(uploaded.getvalue()))
    st.sidebar.success(f"Loaded: {uploaded.name}")
elif DEFAULT_CSV.exists():
    dataset_key = "default:sample_sales.csv"
    con = db.load_csv_to_duckdb(DEFAULT_CSV)
    st.sidebar.info("Using built-in sample_sales.csv")
else:
    st.warning("Upload a CSV file in the sidebar to begin.")
    st.stop()

with st.sidebar.expander("Inspect Table Schema", expanded=False):
    st.code(db.get_schema(con), language="text")

# Reset chat automatically if the user switches to a different CSV file
if st.session_state.get("dataset_key") != dataset_key:
    st.session_state.dataset_key = dataset_key
    st.session_state.messages = []

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
    st.rerun()

# ---------- Render Existing Chat History ----------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("artifacts"):
            render_artifacts(msg["artifacts"])

# ---------- Handle New User Question ----------
if prompt := st.chat_input("Ask a question about your data (e.g., 'Plot revenue by region')"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing data and running SQL..."):
            try:
                # Strip UI-only 'artifacts' keys before sending history to Groq
                api_history = [
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ]
                reply, artifacts = agent.run_analyst_agent(api_history, con)

                st.markdown(reply)
                if artifacts:
                    render_artifacts(artifacts)

                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "artifacts": artifacts}
                )
            except Exception as error:
                st.session_state.messages.pop()
                st.error(f"Error: {error}")