import sqlite3
from pathlib import Path

from src.rewards import compute_group_advantages, run_sql_fast, score_group


def _make_sample_db(tmp_path: Path) -> str:
    db_path = tmp_path / "school.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE students (id INTEGER, name TEXT, score INTEGER)")
    conn.executemany(
        "INSERT INTO students VALUES (?, ?, ?)",
        [(1, "Asha", 95), (2, "Ravi", 80), (3, "Meera", 90)],
    )
    conn.commit()
    conn.close()
    return str(db_path)


def test_score_group_all_tiers(tmp_path):
    db_path = _make_sample_db(tmp_path)
    gold_sql = "SELECT name FROM students WHERE score >= 90"

    completions = [
        "```sql\nSELECT name FROM students WHERE score > 85\n```",  # exact match -> 1.0
        "```sql\nSELECT name FROM students WHERE score < 85\n```",  # valid, wrong rows -> 0.2
        "```sql\nSELECT unknown_col FROM students\n```",            # column error -> 0.0
        "",                                                         # empty -> 0.0
    ]

    rewards, details = score_group(db_path, completions, gold_sql)
    assert rewards == [1.0, 0.2, 0.0, 0.0]
    assert details[0]["match"] is True
    assert details[1]["valid_sql"] is True and details[1]["match"] is False
    assert details[2]["valid_sql"] is False
    assert details[3]["error"] == "EMPTY_SQL"


def test_advantages_mixed_and_uniform():
    # Uniform scores -> all zero (trainer skips)
    assert compute_group_advantages([1.0, 1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0, 0.0]
    assert compute_group_advantages([0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]

    # Mixed scores -> winner positive, losers negative, sum ~ 0
    adv = compute_group_advantages([1.0, 0.2, 0.0, 0.0])
    assert adv[0] > 0
    assert adv[2] < 0 and adv[3] < 0
    assert abs(sum(adv)) < 1e-5


def test_run_sql_fast_rejects_empty(tmp_path):
    db_path = _make_sample_db(tmp_path)
    res = run_sql_fast(db_path, "   ")
    assert res.success is False
    assert res.error == "EMPTY_SQL"