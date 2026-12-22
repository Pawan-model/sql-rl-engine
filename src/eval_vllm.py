import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from src.executor import execution_match
from src.prompts import build_messages, extract_sql
from src.schema import get_db_schema


def load_rows(data_path: str) -> list[dict]:
    with open(data_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_generate(args) -> None:
    """GPU step: load Qwen once in vLLM, hot-swap LoRA adapters, save raw SQL predictions."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = load_rows(args.data_path)
    # Group questions by db_id so the same schema runs back-to-back
    # and hits vLLM's automatic prefix cache.
    rows = sorted(rows, key=lambda r: (r["db_id"], r.get("question_id", 0)))

    db_root = Path(args.db_root)
    schema_cache = {}
    for db_id in sorted(set(r["db_id"] for r in rows)):
        db_path = db_root / db_id / f"{db_id}.sqlite"
        schema_cache[db_id] = get_db_schema(str(db_path), sample_rows=args.sample_rows)
    print(
        f"Loaded {len(rows)} questions across {len(schema_cache)} DBs "
        f"(sample_rows={args.sample_rows})."
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    prompts = []
    prompt_lens = []
    for r in rows:
        msgs = build_messages(schema_cache[r["db_id"]], r["question"], r.get("evidence", ""))
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(text)
        prompt_lens.append(len(tokenizer.encode(text, add_special_tokens=False)))

    max_prompt_tok = max(prompt_lens)
    print(
        f"Prompt tokens -> min: {min(prompt_lens)}, "
        f"avg: {sum(prompt_lens) / len(prompt_lens):.0f}, max: {max_prompt_tok}"
    )
    if max_prompt_tok > args.max_model_len - args.max_new_tokens:
        raise ValueError(
            f"Longest prompt ({max_prompt_tok} tokens) leaves less than "
            f"{args.max_new_tokens} output tokens inside max_model_len={args.max_model_len}."
        )

    runs = []
    if args.include_base:
        runs.append(("base", None))
    for idx, spec in enumerate(args.adapter or [], start=1):
        if "=" not in spec:
            raise ValueError(f"Expected --adapter label=/path/to/dir, got: {spec}")
        label, path = spec.split("=", 1)
        runs.append((label.strip(), LoRARequest(label.strip(), idx, path.strip())))

    if not runs:
        raise ValueError("Pass --include_base and/or at least one --adapter label=/path.")

    has_lora = any(req is not None for _, req in runs)
    print(f"Starting vLLM for {args.model_name} (enable_lora={has_lora})...")
    llm = LLM(
        model=args.model_name,
        dtype="half",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
        enable_lora=has_lora,
        max_lora_rank=args.max_lora_rank if has_lora else 16,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop=["<|im_end|>"],
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, lora_req in runs:
        print(f"\n--- Generating: {label} ({len(prompts)} prompts) ---")
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
        gen_sec = time.perf_counter() - t0
        print(f"Finished {label} in {gen_sec:.1f}s ({gen_sec / len(prompts):.3f}s/question)")

        records = []
        for r, out, n_tok in zip(rows, outputs, prompt_lens):
            raw_text = out.outputs[0].text
            pred_sql = extract_sql(raw_text)
            gold_sql = (r.get("SQL") or r.get("sql") or r.get("query") or "").strip()
            records.append({
                "question_id": r.get("question_id"),
                "db_id": r["db_id"],
                "difficulty": r.get("difficulty", "unknown"),
                "question": r["question"],
                "evidence": r.get("evidence", ""),
                "gold_sql": gold_sql,
                "raw_output": raw_text,
                "pred_sql": pred_sql,
                "prompt_tokens": n_tok,
            })

        pred_path = out_dir / f"preds_{label}.json"
        with open(pred_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "label": label,
                    "model_name": args.model_name,
                    "sample_rows": args.sample_rows,
                    "gen_seconds": round(gen_sec, 2),
                    "records": records,
                },
                f,
                indent=2,
            )
        print(f"Saved raw predictions to {pred_path}")


def _short_error(err: str | None) -> str:
    if not err:
        return "none"
    if err == "EMPTY_SQL":
        return "empty_sql"
    if err == "TIMEOUT":
        return "timeout"
    if err.startswith("GOLD_ERR"):
        return "gold_err"
    low = err.lower()
    if "no such column" in low:
        return "no_such_column"
    if "no such table" in low:
        return "no_such_table"
    if "syntax error" in low:
        return "syntax_error"
    if "ambiguous column" in low:
        return "ambiguous_column"
    if "misuse of aggregate" in low:
        return "aggregate_error"
    return "other_sql_error"


def cmd_grade(args) -> None:
    """CPU step: grade saved prediction JSON files using src/executor.py."""
    db_root = Path(args.db_root)
    summary_rows = []

    for pred_file in args.pred_files:
        pred_path = Path(pred_file)
        with open(pred_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        label = payload["label"]
        records = payload["records"]
        t0 = time.perf_counter()

        by_diff = defaultdict(lambda: {"total": 0, "match": 0, "valid": 0})
        err_counts = Counter()
        total_match = 0
        total_valid = 0

        for rec in records:
            db_id = rec["db_id"]
            db_path = str(db_root / db_id / f"{db_id}.sqlite")
            if not rec["pred_sql"].strip():
                res = {
                    "match": False,
                    "valid_sql": False,
                    "pred_ms": 0.0,
                    "gold_ms": None,
                    "error": "EMPTY_SQL",
                }
            else:
                res = execution_match(
                    db_path,
                    rec["pred_sql"],
                    rec["gold_sql"],
                    timeout_sec=args.timeout_sec,
                )

            rec["match"] = res["match"]
            rec["valid_sql"] = res["valid_sql"]
            rec["pred_ms"] = res["pred_ms"]
            rec["gold_ms"] = res["gold_ms"]
            rec["error"] = res["error"]

            diff = rec.get("difficulty", "unknown")
            by_diff[diff]["total"] += 1
            if res["match"]:
                total_match += 1
                by_diff[diff]["match"] += 1
            if res["valid_sql"]:
                total_valid += 1
                by_diff[diff]["valid"] += 1
            else:
                err_counts[_short_error(res["error"])] += 1

        grade_sec = time.perf_counter() - t0
        n = len(records)
        ex = 100.0 * total_match / max(n, 1)
        valid_rate = 100.0 * total_valid / max(n, 1)

        diff_summary = {
            k: {
                "count": v["total"],
                "ex": round(100.0 * v["match"] / max(v["total"], 1), 2),
                "valid": round(100.0 * v["valid"] / max(v["total"], 1), 2),
            }
            for k, v in sorted(by_diff.items())
        }

        report = {
            "label": label,
            "model_name": payload["model_name"],
            "sample_rows": payload["sample_rows"],
            "gen_seconds": payload["gen_seconds"],
            "grade_seconds": round(grade_sec, 2),
            "num_questions": n,
            "execution_accuracy": round(ex, 2),
            "valid_sql_rate": round(valid_rate, 2),
            "by_difficulty": diff_summary,
            "error_breakdown": dict(err_counts.most_common()),
            "records": records,
        }

        out_path = pred_path.with_name(f"graded_{label}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print(f"\n=== {label} (n={n}, gen={payload['gen_seconds']:.1f}s, grade={grade_sec:.1f}s) ===")
        print(f"Execution Accuracy (EX): {ex:.2f}% ({total_match}/{n})")
        print(f"Valid SQL Rate         : {valid_rate:.2f}% ({total_valid}/{n})")
        for diff, d in diff_summary.items():
            print(f"  - {diff:12s}: EX={d['ex']:6.2f}% | Valid={d['valid']:6.2f}% (n={d['count']})")
        if err_counts:
            print(f"SQL Errors             : {dict(err_counts.most_common())}")
        print(f"Saved graded report to {out_path}")

        summary_rows.append((label, ex, valid_rate, diff_summary, payload["gen_seconds"]))

    if len(summary_rows) > 1:
        print("\n================ COMPARISON TABLE ================")
        print(
            f"{'Model':<12} | {'EX %':>7} | {'Valid %':>8} | "
            f"{'Simple':>7} | {'Moderate':>8} | {'Challeng.':>9} | {'Gen (s)':>7}"
        )
        print("-" * 74)
        for label, ex, valid_rate, ds, gsec in summary_rows:
            s_ex = f"{ds['simple']['ex']:.2f}%" if "simple" in ds else "-"
            m_ex = f"{ds['moderate']['ex']:.2f}%" if "moderate" in ds else "-"
            c_ex = f"{ds['challenging']['ex']:.2f}%" if "challenging" in ds else "-"
            print(
                f"{label:<12} | {ex:>6.2f}% | {valid_rate:>7.2f}% | "
                f"{s_ex:>7} | {m_ex:>8} | {c_ex:>9} | {gsec:>7.1f}"
            )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--data_path", type=str, required=True)
    p_gen.add_argument("--db_root", type=str, required=True)
    p_gen.add_argument("--output_dir", type=str, required=True)
    p_gen.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    p_gen.add_argument("--sample_rows", type=int, default=1)
    p_gen.add_argument("--max_model_len", type=int, default=4608)
    p_gen.add_argument("--max_new_tokens", type=int, default=512)
    p_gen.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    p_gen.add_argument("--max_lora_rank", type=int, default=16)
    p_gen.add_argument("--include_base", action="store_true")
    p_gen.add_argument("--adapter", action="append", default=[], help="label=/path/to/adapter_dir")

    p_grd = sub.add_parser("grade")
    p_grd.add_argument("--db_root", type=str, required=True)
    p_grd.add_argument("--pred_files", nargs="+", required=True)
    p_grd.add_argument("--timeout_sec", type=float, default=5.0)

    args = parser.parse_args()
    if args.mode == "generate":
        cmd_generate(args)
    else:
        cmd_grade(args)


if __name__ == "__main__":
    main()