import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.executor import execution_match
from src.prompts import build_messages, extract_sql
from src.schema import get_db_schema


def load_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model on BIRD Mini-Dev SQLite.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--adapter_path", type=str, default=None, help="Optional LoRA adapter path")
    parser.add_argument("--data_path", type=str, required=True, help="Path to mini_dev_sqlite.jsonl")
    parser.add_argument("--db_root", type=str, required=True, help="Folder containing <db_id>/<db_id>.sqlite")
    parser.add_argument("--output_path", type=str, default="results/baseline_qwen3b.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, default=None, help="Run only first N examples for quick testing")
    args = parser.parse_args()

    # 1. Load exam questions
    rows = load_jsonl(args.data_path)
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loaded {len(rows)} questions from {args.data_path}")

    # 2. Pre-read all 11 DB schemas once so we don't re-read SQLite 500 times
    schema_cache = {}
    for db_id in sorted(set(r["db_id"] for r in rows)):
        db_path = Path(args.db_root) / db_id / f"{db_id}.sqlite"
        schema_cache[db_id] = get_db_schema(str(db_path), sample_rows=3)
    print(f"Cached schemas for {len(schema_cache)} databases.")

    # 3. Load tokenizer and model in fp16 (optimal for Kaggle T4)
    print(f"Loading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"  # Required for batched generation in decoder LLMs
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    # Optional: load a fine-tuned LoRA adapter (used later in Stage 4 & 5)
    if args.adapter_path:
        from peft import PeftModel
        print(f"Loading LoRA adapter: {args.adapter_path}")
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()
    # Turn off default sampling flags so greedy decoding (do_sample=False) runs cleanly
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    # 4. Build all prompts
    prompts = []
    for r in rows:
        msgs = build_messages(
            schema=schema_cache[r["db_id"]],
            question=r["question"],
            evidence=r.get("evidence", ""),
        )
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(text)

    # 5. Generate SQL in batches
    predictions = []
    start_time = time.perf_counter()

    for i in tqdm(range(0, len(prompts), args.batch_size), desc="Generating SQL"):
        batch_prompts = prompts[i : i + args.batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=3584,
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        # Slice off the input prompt tokens so we only decode the newly generated reply
        prompt_len = inputs["input_ids"].shape[1]
        for seq in output_ids:
            gen_text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            predictions.append(gen_text)

    total_gen_sec = time.perf_counter() - start_time

    # 6. Execute every predicted SQL query against SQLite and score it
    records = []
    diff_stats = defaultdict(lambda: {"correct": 0, "total": 0})
    valid_count = 0
    correct_count = 0

    for row, raw_reply in tqdm(zip(rows, predictions), total=len(rows), desc="Executing SQL"):
        pred_sql = extract_sql(raw_reply)
        db_path = str(Path(args.db_root) / row["db_id"] / f"{row['db_id']}.sqlite")
        res = execution_match(db_path, pred_sql, row["SQL"], timeout_sec=5.0)

        diff = row.get("difficulty", "unknown")
        diff_stats[diff]["total"] += 1
        if res["valid_sql"]:
            valid_count += 1
        if res["match"]:
            correct_count += 1
            diff_stats[diff]["correct"] += 1

        records.append({
            "question_id": row.get("question_id"),
            "db_id": row["db_id"],
            "difficulty": diff,
            "question": row["question"],
            "gold_sql": row["SQL"],
            "pred_sql": pred_sql,
            "match": res["match"],
            "valid_sql": res["valid_sql"],
            "pred_ms": res["pred_ms"],
            "error": res["error"],
        })

    # 7. Summarize & save results
    n = len(rows)
    summary = {
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "num_examples": n,
        "execution_accuracy": round(100.0 * correct_count / n, 2),
        "valid_sql_rate": round(100.0 * valid_count / n, 2),
        "avg_gen_sec_per_query": round(total_gen_sec / n, 3),
        "by_difficulty": {
            k: round(100.0 * v["correct"] / v["total"], 2)
            for k, v in sorted(diff_stats.items())
        },
    }

    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()