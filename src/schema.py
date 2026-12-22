import sqlite3
from pathlib import Path


def get_db_schema(db_path: str, sample_rows: int = 1, max_val_len: int = 50) -> str:
    """Return CREATE TABLE DDLs plus compact sample rows for every table in a SQLite DB."""
    if not Path(db_path).exists():
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
    cur = conn.cursor()

    cur.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL;"
    )
    tables = cur.fetchall()

    blocks = []
    for table_name, ddl in tables:
        block = [ddl.strip() + ";"]
        if sample_rows > 0:
            try:
                cur.execute(f'SELECT * FROM "{table_name}" LIMIT {sample_rows};')
                rows = cur.fetchall()
                col_names = [desc[0] for desc in cur.description]
                if rows:
                    block.append(f"/* {len(rows)} sample rows from {table_name}:")
                    block.append(" | ".join(col_names))
                    for r in rows:
                        formatted = [
                            (str(v)[:max_val_len] + "...") if len(str(v)) > max_val_len else str(v)
                            for v in r
                        ]
                        block.append(" | ".join(formatted))
                    block.append("*/")
            except sqlite3.Error:
                pass
        blocks.append("\n".join(block))

    conn.close()
    return "\n\n".join(blocks)