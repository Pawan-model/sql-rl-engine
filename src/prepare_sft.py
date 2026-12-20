import argparse
import json
import random
from pathlib import Path
from transformers import AutoTokenizer

from src.prompts import build_messages
from src.schema import get_db_schema


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--db_root", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--max_tokens", type=int, default=3072)
    parser.add_argument("--max_examples", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    db_root = Path(args.db_root)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    with open(args.data_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    # Cache schemas only for databases that exist on disk
    schema_cache = {}
    missing_dbs = set()
    for r in rows:
        db_id = r["db_id"]
        if db_id in schema_cache or db_id in missing_dbs:
            continue
        db_path = db_root / db_id / f"{db_id}.sqlite"
        if not db_path.exists():
            missing_dbs.add(db_id)
            continue
        try:
            schema_cache[db_id] = get_db_schema(str(db_path), sample_rows=1)
        except Exception:
            missing_dbs.add(db_id)

    print(f"Loaded schemas for {len(schema_cache)} training DBs (skipped {len(missing_dbs)} missing/oversized DBs).")

    examples = []
    skipped_long = 0
    for r in rows:
        db_id = r["db_id"]
        if db_id not in schema_cache:
            continue

        gold_sql = (r.get("SQL") or r.get("sql") or r.get("query") or "").strip()
        if not gold_sql:
            continue

        messages = build_messages(schema_cache[db_id], r["question"], r.get("evidence", ""))
        messages.append({"role": "assistant", "content": f"```sql\n{gold_sql}\n```"})

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        n_tokens = len(tokenizer.encode(text))
        if n_tokens > args.max_tokens:
            skipped_long += 1
            continue

        examples.append({
            "db_id": db_id,
            "messages": messages,
            "num_tokens": n_tokens,
        })

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    if args.max_examples and len(examples) > args.max_examples:
        examples = examples[: args.max_examples]

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    avg_tok = sum(e["num_tokens"] for e in examples) / max(len(examples), 1)
    unique_dbs = len(set(e["db_id"] for e in examples))
    print(f"Saved {len(examples)} SFT examples across {unique_dbs} DBs to {out_path}")
    print(f"Skipped {skipped_long} examples over {args.max_tokens} tokens | Avg length: {avg_tok:.0f} tokens")


if __name__ == "__main__":
    main()