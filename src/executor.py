import multiprocessing as mp
import queue as queue_module
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


@dataclass
class ExecResult:
    success: bool
    rows: Optional[List[Tuple[Any, ...]]] = None
    error: Optional[str] = None
    elapsed_ms: float = 0.0


def _run_query(db_path: str, sql: str, out_queue: mp.Queue) -> None:
    start = time.perf_counter()
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        elapsed = (time.perf_counter() - start) * 1000.0
        out_queue.put(ExecResult(success=True, rows=rows, elapsed_ms=elapsed))
    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000.0
        out_queue.put(ExecResult(success=False, error=str(e), elapsed_ms=elapsed))


def execute_sql(db_path: str, sql: str, timeout_sec: float = 5.0) -> ExecResult:
    out_queue: mp.Queue = mp.Queue()
    proc = mp.Process(target=_run_query, args=(db_path, sql, out_queue))
    proc.start()

    try:
        result = out_queue.get(timeout=timeout_sec)
        proc.join(timeout=1.0)
        return result
    except queue_module.Empty:
        if proc.is_alive():
            proc.terminate()
            proc.join()
        return ExecResult(success=False, error="TIMEOUT", elapsed_ms=timeout_sec * 1000.0)


def execution_match(db_path: str, pred_sql: str, gold_sql: str, timeout_sec: float = 5.0) -> dict:
    pred = execute_sql(db_path, pred_sql, timeout_sec)
    if not pred.success:
        return {
            "match": False,
            "valid_sql": False,
            "pred_ms": pred.elapsed_ms,
            "gold_ms": None,
            "error": pred.error,
        }

    gold = execute_sql(db_path, gold_sql, timeout_sec)
    if not gold.success:
        return {
            "match": False,
            "valid_sql": True,
            "pred_ms": pred.elapsed_ms,
            "gold_ms": gold.elapsed_ms,
            "error": f"GOLD_ERR: {gold.error}",
        }

    # Official BIRD EX metric: order-invariant result set comparison
    is_match = set(pred.rows) == set(gold.rows)
    return {
        "match": is_match,
        "valid_sql": True,
        "pred_ms": pred.elapsed_ms,
        "gold_ms": gold.elapsed_ms,
        "error": None,
    }