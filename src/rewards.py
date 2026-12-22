import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

from src.prompts import extract_sql

MAX_ROWS = 10_000


@dataclass
class FastExecResult:
    success: bool
    rows: Optional[List[Tuple[Any, ...]]] = None
    error: Optional[str] = None


def run_sql_fast(db_path: str, sql: str, timeout_sec: float = 3.0) -> FastExecResult:
    """Run a read-only SQLite query in-process with a built-in stopwatch timeout."""
    if not sql or not sql.strip():
        return FastExecResult(success=False, error="EMPTY_SQL")

    conn = None
    try:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True)

        deadline = time.perf_counter() + timeout_sec

        def _check_timeout() -> int:
            return 1 if time.perf_counter() > deadline else 0

        # SQLite calls _check_timeout every 10,000 internal steps; returning 1 aborts the query.
        conn.set_progress_handler(_check_timeout, 10_000)

        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(MAX_ROWS)
        return FastExecResult(success=True, rows=rows)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e).lower():
            return FastExecResult(success=False, error="TIMEOUT")
        return FastExecResult(success=False, error=str(e))
    except Exception as e:
        return FastExecResult(success=False, error=str(e))
    finally:
        if conn is not None:
            conn.close()


def score_group(
    db_path: str,
    completions: List[str],
    gold_sql: str,
    timeout_sec: float = 3.0,
) -> Tuple[List[float], List[dict]]:
    """Grade a group of candidate model replies for one question.

    Reward tiers:
      0.0 -> empty, syntax/column error, or timeout
      0.2 -> valid SQL that runs cleanly, but returns wrong rows
      1.0 -> valid SQL whose result set matches gold_sql
    """
    gold_res = run_sql_fast(db_path, gold_sql, timeout_sec=timeout_sec)
    if not gold_res.success or gold_res.rows is None:
        # If the reference answer itself fails on this DB, give 0.0 to all so GRPO skips it.
        zeros = [0.0] * len(completions)
        details = [{"pred_sql": "", "valid_sql": False, "match": False, "error": f"GOLD_ERR: {gold_res.error}"}] * len(completions)
        return zeros, details

    gold_set = set(gold_res.rows)
    rewards: List[float] = []
    details: List[dict] = []

    for text in completions:
        pred_sql = extract_sql(text)
        pred_res = run_sql_fast(db_path, pred_sql, timeout_sec=timeout_sec)

        if not pred_res.success or pred_res.rows is None:
            rewards.append(0.0)
            details.append({
                "pred_sql": pred_sql,
                "valid_sql": False,
                "match": False,
                "error": pred_res.error,
            })
        elif set(pred_res.rows) == gold_set:
            rewards.append(1.0)
            details.append({
                "pred_sql": pred_sql,
                "valid_sql": True,
                "match": True,
                "error": None,
            })
        else:
            rewards.append(0.2)
            details.append({
                "pred_sql": pred_sql,
                "valid_sql": True,
                "match": False,
                "error": None,
            })

    return rewards, details


def compute_group_advantages(rewards: List[float]) -> List[float]:
    """Turn raw group rewards into zero-mean, unit-scale GRPO advantages."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(variance)

    # All guesses scored the exact same -> no winner or loser -> skip update.
    if std < 1e-6:
        return [0.0] * len(rewards)

    return [(r - mean) / (std + 1e-6) for r in rewards]