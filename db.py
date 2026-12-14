import re
import duckdb
import pandas as pd

# SQL keywords that modify or delete data — blocked so the agent stays read-only
FORBIDDEN_SQL = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|CREATE|REPLACE|ATTACH|COPY)\b",
    re.IGNORECASE,
)


def load_csv_to_duckdb(file_source) -> duckdb.DuckDBPyConnection:
    """Load a CSV into an in-memory DuckDB table named 'data'."""
    con = duckdb.connect(database=":memory:")
    df = pd.read_csv(file_source)
    df.columns = [
        re.sub(r"\W+", "_", col.strip().lower()).strip("_") for col in df.columns
    ]
    con.register("data", df)
    return con


def get_schema(con: duckdb.DuckDBPyConnection) -> str:
    """Return table row count, column types, and 3 sample rows for the LLM."""
    row_count = con.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    columns = con.execute("DESCRIBE data").fetchdf()[["column_name", "column_type"]]
    sample = con.execute("SELECT * FROM data LIMIT 3").fetchdf()

    return (
        f"Table name: data (Total rows: {row_count})\n\n"
        f"Columns & Types:\n{columns.to_string(index=False)}\n\n"
        f"Sample Rows:\n{sample.to_string(index=False)}"
    )


def run_sql(
    con: duckdb.DuckDBPyConnection, query: str
) -> tuple[pd.DataFrame | None, str]:
    """Validate and run a read-only SQL query, returning (dataframe, text_summary)."""
    cleaned = query.strip().rstrip(";")

    if not cleaned.lower().startswith(("select", "with")):
        return None, "Error: Only SELECT or WITH queries are allowed."

    if FORBIDDEN_SQL.search(cleaned):
        return None, "Error: Write or destructive SQL keywords are blocked."

    try:
        df = con.execute(cleaned).fetchdf()
        if df.empty:
            return df, "Query ran successfully, but returned 0 rows."
        preview = df.head(30).to_string(index=False)
        return df, f"Returned {len(df)} rows:\n{preview}"
    except Exception as error:
        return None, f"SQL Error: {error}"