from src.eval_tts import select_best_candidate
from src.rewards import FastExecResult


def test_vote_prefers_non_empty_consensus():
    cands = [
        ("SELECT bad1", FastExecResult(True, rows=[]), True),
        ("SELECT bad2", FastExecResult(True, rows=[]), False),
        ("SELECT bad3", FastExecResult(True, rows=[]), False),
        ("SELECT good1", FastExecResult(True, rows=[(42,)]), False),
        ("SELECT good2", FastExecResult(True, rows=[(42,)]), False),
        ("SELECT crash", FastExecResult(False, error="no such column: x"), False),
    ]
    sql, res = select_best_candidate(cands)
    assert res.rows == [(42,)]
    assert sql == "SELECT good1"


def test_vote_picks_majority_non_empty_and_breaks_ties_with_priority():
    cands = [
        ("SELECT a", FastExecResult(True, rows=[("A",)]), True),
        ("SELECT b", FastExecResult(True, rows=[("B",)]), False),
        ("SELECT b2", FastExecResult(True, rows=[("B",)]), False),
        ("SELECT a2", FastExecResult(True, rows=[("A",)]), False),
    ]
    sql, res = select_best_candidate(cands)
    assert res.rows == [("A",)]
    assert sql == "SELECT a"


def test_vote_falls_back_to_repaired_when_all_crash():
    cands = [
        ("SELECT g", FastExecResult(False, error="err1"), True),
        ("SELECT s", FastExecResult(False, error="err2"), False),
        ("SELECT r", FastExecResult(False, error="err3"), True),
    ]
    sql, _ = select_best_candidate(cands)
    assert sql == "SELECT r"