# SQL & CSV Data Analyst Agent

An interactive data analysis assistant built with **Streamlit**, **DuckDB**, **Pandas**, and **Groq**. Upload any CSV dataset, ask analytical questions in plain English, and inspect the generated SQL queries, data tables, and charts.

## Architecture

- **`db.py` (Data & Safety Layer):** Normalizes CSV column headers to clean `snake_case`, registers datasets into an in-memory DuckDB table (`data`), inspects schemas, and enforces read-only SQL execution (`SELECT` / `WITH` only, blocking destructive keywords).
- **`agent.py` (Tool-Calling Orchestrator):** Runs a 5-round Groq tool loop (`openai/gpt-oss-120b`) with three tools (`inspect_schema`, `query_database`, `create_chart`), self-correcting SQL errors and capturing Pandas DataFrames as UI artifacts.
- **`app.py` (Streamlit Interface):** Provides CSV upload, a live schema inspector, chat history management, collapsible SQL transparency, and automatic bar/line/area chart rendering.

## Quickstart

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate