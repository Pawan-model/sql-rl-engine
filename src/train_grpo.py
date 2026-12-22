import argparse
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.prompts import build_messages
from src.rewards import compute_group_advantages, score_group
from src.schema import get_db_schema


def load_dataset_rows(data_path: str) -> List[dict]:
    path = Path(data_path)
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _trim_completion(comp_ids: torch.Tensor, eos_id: int, pad_id: int) -> torch.Tensor:
    """Keep tokens up through the first EOS token and drop trailing padding."""
    tokens = comp_ids.tolist()
    if eos_id in tokens:
        end = tokens.index(eos_id) + 1
        tokens = tokens[:end]
    else:
        while tokens and tokens[-1] == pad_id:
            tokens.pop()
    return torch.tensor(tokens, dtype=comp_ids.dtype, device=comp_ids.device)


def _completion_logprobs(
    model,
    prompt_ids: torch.Tensor,
    comp_ids: torch.Tensor,
) -> torch.Tensor:
    """Return per-token log-probabilities for comp_ids given prompt_ids (in fp32)."""
    full_ids = torch.cat([prompt_ids, comp_ids], dim=0).unsqueeze(0)  # [1, P + T]
    logits = model(input_ids=full_ids).logits  # [1, P + T, V]
    p_len = prompt_ids.shape[0]
    t_len = comp_ids.shape[0]

    # Token at position t is predicted by logits at position t - 1
    shift_logits = logits[:, p_len - 1 : p_len + t_len - 1, :].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    target = comp_ids.unsqueeze(0).unsqueeze(-1)  # [1, T, 1]
    return log_probs.gather(-1, target).squeeze(0).squeeze(-1)  # [T]


def prepare_training_pool(
    data_path: str,
    db_root: str,
    tokenizer,
    sample_rows: int,
    max_prompt_tokens: int,
) -> List[dict]:
    raw_rows = load_dataset_rows(data_path)
    db_root_path = Path(db_root)

    # Index available SQLite DBs on disk
    available_dbs = {}
    for sqlite_file in db_root_path.rglob("*.sqlite"):
        available_dbs[sqlite_file.stem] = str(sqlite_file)

    schema_cache = {}
    pool = []
    skipped_missing_db = 0
    skipped_too_long = 0

    for r in raw_rows:
        db_id = r.get("db_id")
        gold_sql = (r.get("SQL") or r.get("sql") or r.get("query") or "").strip()
        if not db_id or db_id not in available_dbs or not gold_sql:
            skipped_missing_db += 1
            continue

        if db_id not in schema_cache:
            schema_cache[db_id] = get_db_schema(available_dbs[db_id], sample_rows=sample_rows)

        msgs = build_messages(schema_cache[db_id], r["question"], r.get("evidence", ""))
        prompt_text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

        if len(prompt_ids) > max_prompt_tokens:
            skipped_too_long += 1
            continue

        pool.append({
            "db_id": db_id,
            "db_path": available_dbs[db_id],
            "gold_sql": gold_sql,
            "prompt_ids": prompt_ids,
        })

    print(
        f"GRPO pool ready: {len(pool)} questions across {len(schema_cache)} DBs "
        f"(skipped {skipped_missing_db} missing-DB, {skipped_too_long} >{max_prompt_tokens} tok)."
    )
    return pool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--db_root", type=str, required=True)
    parser.add_argument("--sft_adapter_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--sample_rows", type=int, default=1)
    parser.add_argument("--max_prompt_tokens", type=int, default=2560)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--sql_timeout", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    pool = prepare_training_pool(
        args.data_path, args.db_root, tokenizer, args.sample_rows, args.max_prompt_tokens
    )
    if not pool:
        raise ValueError("Training pool is empty. Check --data_path and --db_root.")

    print(f"Loading 4-bit base model: {args.model_name}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.float16,
    )
    base_model = prepare_model_for_kbit_training(
        base_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    print(f"Loading trainable 'default' and frozen 'ref' adapters from {args.sft_adapter_dir}")
    model = PeftModel.from_pretrained(
        base_model, args.sft_adapter_dir, adapter_name="default", is_trainable=True
    )
    model.load_adapter(args.sft_adapter_dir, adapter_name="ref", is_trainable=False)
    model.set_adapter("default")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    optimizer.zero_grad()

    device = torch.device("cuda:0")
    order = list(range(len(pool)))
    random.shuffle(order)
    cursor = 0

    opt_step = 0
    accum_count = 0
    seen_questions = 0
    skipped_uniform = 0

    recent_rewards: List[float] = []
    recent_ex: List[float] = []
    recent_valid: List[float] = []
    recent_kl: List[float] = []
    t_start = time.perf_counter()

    while opt_step < args.max_steps:
        if cursor >= len(order):
            random.shuffle(order)
            cursor = 0
        item = pool[order[cursor]]
        cursor += 1
        seen_questions += 1

        prompt_ids = torch.tensor(item["prompt_ids"], dtype=torch.long, device=device)

        # 1. Rollout: generate G candidate SQL queries with the current policy
        model.set_adapter("default")
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_out = model.generate(
                input_ids=prompt_ids.unsqueeze(0),
                attention_mask=torch.ones((1, prompt_ids.shape[0]), dtype=torch.long, device=device),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                num_return_sequences=args.group_size,
                eos_token_id=eos_id,
                pad_token_id=pad_id,
            )

        p_len = prompt_ids.shape[0]
        comp_tensors: List[torch.Tensor] = []
        comp_texts: List[str] = []
        for i in range(args.group_size):
            c_ids = _trim_completion(gen_out[i, p_len:], eos_id, pad_id)
            comp_tensors.append(c_ids)
            comp_texts.append(tokenizer.decode(c_ids, skip_special_tokens=True))

        # 2. Live SQLite grading + group advantages
        rewards, details = score_group(
            item["db_path"], comp_texts, item["gold_sql"], timeout_sec=args.sql_timeout
        )
        advantages = compute_group_advantages(rewards)

        recent_rewards.append(sum(rewards) / len(rewards))
        recent_ex.append(sum(1.0 for d in details if d["match"]) / len(details))
        recent_valid.append(sum(1.0 for d in details if d["valid_sql"]) / len(details))

        if all(a == 0.0 for a in advantages):
            skipped_uniform += 1
            continue

        # 3. Reference log-probs under frozen 'ref' adapter (sft_ep1)
        model.set_adapter("ref")
        model.eval()
        model.config.use_cache = False
        ref_logps_list: List[torch.Tensor] = []
        with torch.no_grad():
            for c_ids in comp_tensors:
                if c_ids.numel() == 0:
                    ref_logps_list.append(torch.empty(0, device=device))
                else:
                    ref_logps_list.append(_completion_logprobs(model, prompt_ids, c_ids))

        # 4. Policy gradient + KL leash under trainable 'default' adapter (1 completion at a time)
        model.set_adapter("default")
        model.train()
        model.config.use_cache = False

        q_kls = []
        for c_ids, ref_lp, adv in zip(comp_tensors, ref_logps_list, advantages):
            if c_ids.numel() == 0:
                continue
            pol_lp = _completion_logprobs(model, prompt_ids, c_ids)
            log_ratio = torch.clamp(ref_lp - pol_lp, min=-10.0, max=10.0)
            kl = torch.exp(log_ratio) - log_ratio - 1.0  # non-negative per-token KL estimate

            loss_i = (-adv * pol_lp.mean() + args.kl_beta * kl.mean()) / (
                args.group_size * args.grad_accum_steps
            )
            loss_i.backward()
            q_kls.append(kl.mean().item())

        if q_kls:
            recent_kl.append(sum(q_kls) / len(q_kls))

        accum_count += 1
        if accum_count >= args.grad_accum_steps:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item()
            optimizer.step()
            optimizer.zero_grad()
            accum_count = 0
            opt_step += 1

            elapsed = time.perf_counter() - t_start
            avg_r = sum(recent_rewards[-20:]) / max(len(recent_rewards[-20:]), 1)
            avg_ex = 100.0 * sum(recent_ex[-20:]) / max(len(recent_ex[-20:]), 1)
            avg_v = 100.0 * sum(recent_valid[-20:]) / max(len(recent_valid[-20:]), 1)
            avg_kl = sum(recent_kl[-20:]) / max(len(recent_kl[-20:]), 1)

            print(
                f"step {opt_step:3d}/{args.max_steps} | seen={seen_questions} (skip={skipped_uniform}) | "
                f"reward={avg_r:.3f} | ex={avg_ex:5.1f}% | valid={avg_v:5.1f}% | "
                f"kl={avg_kl:.4f} | gnorm={grad_norm:.3f} | {elapsed/60:.1f}m",
                flush=True,
            )

            if args.save_every > 0 and opt_step % args.save_every == 0 and opt_step < args.max_steps:
                ckpt_dir = out_dir / f"checkpoint-{opt_step}"
                model.set_adapter("default")
                model.save_pretrained(ckpt_dir, selected_adapters=["default"])
                tokenizer.save_pretrained(ckpt_dir)
                print(f"Saved checkpoint -> {ckpt_dir}", flush=True)

    final_dir = out_dir / "final_adapter"
    model.set_adapter("default")
    model.save_pretrained(final_dir, selected_adapters=["default"])
    tokenizer.save_pretrained(final_dir)
    print(f"Finished GRPO! Saved final adapter -> {final_dir}")


if __name__ == "__main__":
    main()