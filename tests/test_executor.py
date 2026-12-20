import sqlite3
from src.executor import execute_sql, execution_match
from src.schema import get_db_schema


def _make_temp_db(tmp_path):
    db_file = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE users (id INTEGER, name TEXT, score INT);")
    conn.executemany(
        "INSERT INTO users VALUES (?, ?, ?);",
        [(1, "Alice", 90), (2, "Bob", 80), (3, "Cara", 90)],
    )
    conn.commit()
    conn.close()
    return str(db_file)


def test_execution_match_order_invariant(tmp_path):
    db = _make_temp_db(tmp_path)
    res = execution_match(
        db,
        pred_sql="SELECT name FROM users WHERE score = 90 ORDER BY name DESC;",
        gold_sql="SELECT name FROM users WHERE score = 90 ORDER BY name ASC;",
    )
    assert res["valid_sql"] is True
    assert res["match"] is True


def test_readonly_blocks_writes(tmp_path):
    db = _make_temp_db(tmp_path)
    res = execute_sql(db, "DROP TABLE users;")
    assert res.success is False


def test_schema_extraction(tmp_path):
    db = _make_temp_db(tmp_path)
    schema = get_db_schema(db, sample_rows=2)
    assert "CREATE TABLE users" in schema
    assert "Alice" in schema