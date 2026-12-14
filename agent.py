import json
import os
import duckdb
from dotenv import load_dotenv
from groq import Groq
import db

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"
MAX_TOOL_ROUNDS = 5

SYSTEM_PROMPT = """
You are a senior data analyst assistant querying an in-memory DuckDB table named 'data'.
You have three tools:
- inspect_schema: check column names, data types, and sample rows before writing SQL.
- query_database: run read-only SELECT or WITH SQL queries to answer numerical or tabular questions.
- create_chart: run a SELECT SQL query and plot a bar, line, or area chart when visual trends or comparisons help.

Rules:
1. Always inspect_schema first if you do not yet know the exact column names and types.
2. Never calculate totals, averages, or counts in your head—use query_database for exact numbers.
3. If a SQL query returns an error, read the error message, fix your SQL syntax or column name, and retry.
4. Keep final explanations clear, concise, and grounded strictly in the query results.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_schema",
            "description": "Get the table row count, column names, SQL data types, and 3 sample rows.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_database",
            "description": "Execute a read-only SQL SELECT query on the 'data' table.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "A valid DuckDB SELECT or WITH query using table 'data'.",
                    }
                },
                "required": ["sql"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_chart",
            "description": "Run a SQL SELECT query and render a chart (bar, line, or area) in the UI.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sql": {
                        "type": "string",
                        "description": "DuckDB SELECT query returning the data to plot.",
                    },
                    "chart_type": {
                        "type": "string",
                        "enum": ["bar", "line", "area"],
                        "description": "Type of chart to render.",
                    },
                    "x_column": {
                        "type": "string",
                        "description": "Column name from the query result for the X-axis.",
                    },
                    "y_column": {
                        "type": "string",
                        "description": "Numeric column name from the query result for the Y-axis.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Short descriptive chart title.",
                    },
                },
                "required": ["sql", "chart_type", "x_column", "y_column", "title"],
            },
        },
    },
]


def execute_tool(
    name: str,
    arguments: str,
    con: duckdb.DuckDBPyConnection,
    artifacts: list[dict],
) -> str:
    """Route the LLM's tool call to the matching Python database function."""
    try:
        args = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        return "Error: Invalid JSON arguments."

    if name == "inspect_schema":
        return db.get_schema(con)

    if name == "query_database":
        sql = str(args.get("sql", ""))
        df, summary = db.run_sql(con, sql)
        if df is not None and not df.empty:
            artifacts.append({"kind": "table", "sql": sql, "df": df})
        return summary

    if name == "create_chart":
        sql = str(args.get("sql", ""))
        chart_type = str(args.get("chart_type", "bar"))
        x_col = str(args.get("x_column", ""))
        y_col = str(args.get("y_column", ""))
        title = str(args.get("title", "Chart"))

        df, summary = db.run_sql(con, sql)
        if df is None or df.empty:
            return summary
        if x_col not in df.columns or y_col not in df.columns:
            return f"Error: Columns {list(df.columns)} do not match x='{x_col}', y='{y_col}'."

        artifacts.append(
            {
                "kind": "chart",
                "sql": sql,
                "chart_type": chart_type,
                "df": df,
                "x": x_col,
                "y": y_col,
                "title": title,
            }
        )
        return f"Chart '{title}' generated ({len(df)} data points).\n{summary}"

    return f"Error: Unknown tool '{name}'."


def run_analyst_agent(
    history: list[dict],
    con: duckdb.DuckDBPyConnection,
) -> tuple[str, list[dict]]:
    """Run the multi-round tool loop and return (final_answer, visual_artifacts)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history
    artifacts: list[dict] = []

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:
            return msg.content or "", artifacts

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            result = execute_tool(
                tc.function.name,
                tc.function.arguments,
                con,
                artifacts,
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return "I reached the tool-round limit before finishing the analysis.", artifacts