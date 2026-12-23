import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.prompts import SYSTEM_PROMPT, build_messages, extract_sql
from src.rewards import FastExecResult, run_sql_fast
from src.schema import get_db_schema


def load_jsonl(path: str) -> List[dict]:
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def categorize_error(err: Optional[str]) -> str:
    if not err:
        return "none"
    low = err.lower()
    if "no such column" in low:
        return "no_such_column"
    if "no such table" in low:
        return "no_such_table"
    if "syntax error" in low:
        return "syntax_error"
    if "ambiguous column" in low:
        return "ambiguous_column"
    if "timeout" in low:
        return "timeout"
    return "other_sql_error"


def build_repair_messages(
    schema: str,
    question: str,
    evidence: str,
    failed_sql: str,
    error_msg: str,
) -> List[Dict[str, str]]:
    """Build a 1-turn self-correction prompt using the exact SQLite error."""
    parts = [f"### Database Schema:\n{schema}"]
    if evidence and evidence.strip():
        parts.append(f"### Hint:\n{evidence.strip()}")
    parts.append(f"### Question:\n{question.strip()}")
    parts.append(f"### Previous SQL Query (Failed):\n```sql\n{failed_sql}\n```")
    parts.append(f"### SQLite Error:\n{error_msg}")
    parts.append(
        "Fix the SQLite error above using ONLY valid tables and columns from the schema. "
        "Return ONLY the corrected SQLite query inside a ```sql``` code block:"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def select_best_candidate(
    candidates: List[Tuple[str, FastExecResult, bool]],
) -> Tuple[str, FastExecResult]:
    """Pick the consensus SQL query via execution-guided majority voting.

    Each item in `candidates` is (sql, exec_result, is_priority).
    Strategy:
      1. Ignore crashed queries when at least one valid query exists.
      2. Prefer non-empty result sets over empty `[]` (empty results are often bad filters).
      3. Within the winning pool, pick the result set with the most votes.
         Tie-breaker: prefer a cluster containing a priority (greedy/repaired) query.
    """
    valid = [(sql, res, prio) for sql, res, prio in candidates if res.success and res.rows is not None]
    if not valid:
        # All crashed: prefer the last priority candidate (repaired if available, else greedy)
        prio_items = [(sql, res) for sql, res, prio in candidates if prio]
        return prio_items[-1] if prio_items else (candidates[0][0], candidates[0][1])

    non_empty = [(sql, res, prio) for sql, res, prio in valid if len(res.rows) > 0]
    pool = non_empty if non_empty else valid

    clusters: Dict[frozenset, List[Tuple[str, FastExecResult, bool]]] = defaultdict(list)
    for sql, res, prio in pool:
        key = frozenset(res.rows)
        clusters[key].append((sql, res, prio))

    best_cluster = max(
        clusters.values(),
        key=lambda grp: (len(grp), any(p for _, _, p in grp)),
    )
    # Return the priority SQL inside the winning cluster if present, else the first one
    for sql, res, prio in best_cluster:
        if prio:
            return sql, res
    return best_cluster[0][0], best_cluster[0][1]


def evaluate_predictions(
    name: str,
    rows: List[dict],
    db_map: Dict[str, str],
    preds: List[Tuple[str, FastExecResult]],
    gold_cache: List[FastExecResult],
) -> dict:
    total = len(rows)
    correct = 0
    valid_cnt = 0
    by_diff = defaultdict(lambda: {"n": 0, "ex": 0, "valid": 0})
    err_counts = Counter()
    records = []

    for row, (pred_sql, pred_res), gold_res in zip(rows, preds, gold_cache):
        diff = row.get("difficulty", "unknown")
        by_diff[diff]["n"] += 1

        is_valid = bool(pred_res.success and pred_res.rows is not None)
        is_match = False
        if is_valid:
            valid_cnt += 1
            by_diff[diff]["valid"] += 1
            if gold_res.success and gold_res.rows is not None:
                is_match = set(pred_res.rows) == set(gold_res.rows)
        else:
            err_counts[categorize_error(pred_res.error)] += 1

        if is_match:
            correct += 1
            by_diff[diff]["ex"] += 1

        records.append({
            "question_id": row.get("question_id"),
            "db_id": row["db_id"],
            "difficulty": diff,
            "pred_sql": pred_sql,
            "valid_sql": is_valid,
            "match": is_match,
            "error": pred_res.error,
        })

    ex_pct = 100.0 * correct / total
    valid_pct = 100.0 * valid_cnt / total
    print(f"\n=== {name} (n={total}) ===")
    print(f"Execution Accuracy (EX): {ex_pct:.2f}% ({correct}/{total})")
    print(f"Valid SQL Rate         : {valid_pct:.2f}% ({valid_cnt}/{total})")
    for d in sorted(by_diff):
        st = by_diff[d]
        d_ex = 100.0 * st["ex"] / st["n"]
        d_v = 100.0 * st["valid"] / st["n"]
        print(f"- {d:11s} : EX= {d_ex:5.2f}% | Valid= {d_v:5.2f}% (n={st['n']})")
    print(f"SQL Errors             : {dict(err_counts)}")

    return {
        "name": name,
        "total": total,
        "ex_pct": round(ex_pct, 2),
        "valid_pct": round(valid_pct, 2),
        "by_difficulty": {
            d: {
                "n": st["n"],
                "ex_pct": round(100.0 * st["ex"] / st["n"], 2),
                "valid_pct": round(100.0 * st["valid"] / st["n"], 2),
            }
            for d, st in by_diff.items()
        },
        "sql_errors": dict(err_counts),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--db_root", type=str, required=True)
    parser.add_argument("--adapter_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--sample_rows", type=int, default=2)
    parser.add_argument("--num_samples", type=int, default=7, help="Sampled candidates (+1 greedy)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_model_len", type=int, default=5120)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--sql_timeout", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t0 = time.perf_counter()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.data_path)
    db_map = {p.stem: str(p) for p in Path(args.db_root).rglob("*.sqlite")}

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    schema_cache: Dict[str, str] = {}
    prompts: List[str] = []

    for r in rows:
        db_id = r["db_id"]
        if db_id not in schema_cache:
            schema_cache[db_id] = get_db_schema(db_map[db_id], sample_rows=args.sample_rows)
        msgs = build_messages(schema_cache[db_id], r["question"], r.get("evidence", ""))
        prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    print(f"Loading vLLM ({args.model_name}) + LoRA ({args.adapter_dir})...")
    llm = LLM(
        model=args.model_name,
        dtype="half",
        enable_lora=True,
        max_lora_rank=64,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.85,
    )
    lora_req = LoRARequest("grpo_tts", 1, args.adapter_dir)

    # Pass 1a: 1 greedy candidate per question
    print(f"Pass 1a: Generating greedy SQL for {len(prompts)} questions...")
    greedy_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    greedy_outs = llm.generate(prompts, greedy_params, lora_request=lora_req)

    # Pass 1b: K sampled candidates per question
    print(f"Pass 1b: Generating {args.num_samples} sampled candidates per question (T={args.temperature})...")
    sample_params = SamplingParams(
        n=args.num_samples,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    sample_outs = llm.generate(prompts, sample_params, lora_request=lora_req)

    # Execute all candidates on SQLite
    print("Executing all candidates on SQLite...")
    all_candidates: List[List[Tuple[str, FastExecResult, bool]]] = []
    greedy_preds: List[Tuple[str, FastExecResult]] = []
    repair_indices: List[int] = []
    repair_prompts: List[str] = []

    for idx, (row, g_out, s_out) in enumerate(zip(rows, greedy_outs, sample_outs)):
        db_path = db_map[row["db_id"]]
        cands: List[Tuple[str, FastExecResult, bool]] = []

        g_sql = extract_sql(g_out.outputs[0].text)
        g_res = run_sql_fast(db_path, g_sql, timeout_sec=args.sql_timeout)
        cands.append((g_sql, g_res, True))
        greedy_preds.append((g_sql, g_res))

        # Deduplicate identical SQL strings to save execution time, while keeping vote multiplicity
        exec_cache: Dict[str, FastExecResult] = {g_sql: g_res}
        for comp in s_out.outputs:
            s_sql = extract_sql(comp.text)
            if s_sql not in exec_cache:
                exec_cache[s_sql] = run_sql_fast(db_path, s_sql, timeout_sec=args.sql_timeout)
            cands.append((s_sql, exec_cache[s_sql], False))

        all_candidates.append(cands)

        # Queue 1-turn error repair whenever the greedy query crashed
        if not g_res.success:
            r_msgs = build_repair_messages(
                schema_cache[row["db_id"]],
                row["question"],
                row.get("evidence", ""),
                g_sql,
                g_res.error or "Unknown SQLite error",
            )
            r_prompt = tokenizer.apply_chat_template(r_msgs, tokenize=False, add_generation_prompt=True)
            repair_indices.append(idx)
            repair_prompts.append(r_prompt)

    vote_only_preds = [select_best_candidate(cands) for cands in all_candidates]

    # Pass 2: 1-Turn SQLite Error Repair for crashed greedy queries
    print(f"Pass 2: Repairing {len(repair_prompts)} crashed greedy queries...")
    if repair_prompts:
        repair_outs = llm.generate(repair_prompts, greedy_params, lora_request=lora_req)
        repaired_valid = 0
        for idx, r_out in zip(repair_indices, repair_outs):
            db_path = db_map[rows[idx]["db_id"]]
            r_sql = extract_sql(r_out.outputs[0].text)
            r_res = run_sql_fast(db_path, r_sql, timeout_sec=args.sql_timeout)
            if r_res.success:
                repaired_valid += 1
            all_candidates[idx].append((r_sql, r_res, True))
        print(f"Repair pass fixed {repaired_valid}/{len(repair_prompts)} crashed queries into valid SQL.")

    vote_repair_preds = [select_best_candidate(cands) for cands in all_candidates]

    # Grade all 3 modes against gold SQL
    print("Grading against gold SQL...")
    gold_cache = [
        run_sql_fast(db_map[r["db_id"]], (r.get("SQL") or r.get("sql") or "").strip(), timeout_sec=10.0)
        for r in rows
    ]

    rep_greedy = evaluate_predictions("grpo_step40_greedy", rows, db_map, greedy_preds, gold_cache)
    rep_vote = evaluate_predictions("grpo_step40_vote8", rows, db_map, vote_only_preds, gold_cache)
    rep_tts = evaluate_predictions("grpo_step40_vote8_repair", rows, db_map, vote_repair_preds, gold_cache)

    out_path = out_dir / "graded_grpo_step40_tts.json"
    out_path.write_text(json.dumps(rep_tts, indent=2), encoding="utf-8")
    print(f"\nSaved full TTS report -> {out_path} (total time: {(time.perf_counter() - t0)/60:.1f}m)")


if __name__ == "__main__":
    main()