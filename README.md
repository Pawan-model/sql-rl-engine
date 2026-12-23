# SQL-RL-Engine: Execution-Guided GRPO & Test-Time Scaling for Text-to-SQL

An end-to-end post-training and inference-time scaling pipeline that turns **`Qwen2.5-Coder-3B-Instruct`** into an execution-grounded Text-to-SQL engine on free Kaggle T4 GPUs—improving Execution Accuracy (EX) on the official **BIRD Dev** benchmark by **+13.80 pts** (`39.80% → 53.60%`) and Valid SQL Rate by **+25.20 pts** (`72.00% → 97.20%`) while cutting `no_such_column` hallucinations by **89%**.

---

## Benchmark Results (Official BIRD Dev, `n=500`, `seed=42`, 11 Unseen DBs)

| Stage | Model / Inference Pipeline | EX % | Valid SQL % | Simple (n=303) | Moderate (n=154) | Challenging (n=43) | `no_such_column` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Base | `Qwen2.5-Coder-3B-Instruct` (greedy) | 39.80% (199) | 72.00% (360) | 48.51% | 26.62% | 25.58% | 117 |
| 2. SFT | `sft_ep1` QLoRA (greedy) | 49.00% (245) | 85.20% (426) | 56.44% | 36.36% | **41.86%** | 68 |
| 3. GRPO | `grpo_step40` (greedy, `rows=1`) | 50.00% (250) | 86.60% (433) | 57.43% | 38.31% | 39.53% | 62 |
| 3. GRPO | `grpo_step80` (greedy, `rows=1`) | 49.20% (246) | 88.80% (444) | 56.77% | 38.31% | 34.88% | 50 |
| 4. TTS | `grpo_step40` + `Vote@8` (`rows=2`) | 53.20% (266) | 96.80% (484) | 60.07% | **42.86%** | **41.86%** | 14 |
| 4. TTS | **`grpo_step40` + `Vote@8` + 1-Turn Repair** | **53.60% (268)** | **97.20% (486)** | **60.73%** | **42.86%** | **41.86%** | **13** |

* **Zero syntax/timeout failures** across all 500 unseen questions in the final TTS pipeline (`0` `syntax_error`, `0` `timeout`, `0` `other_sql_error`).
* **Largest gains on harder queries:** **+16.24 pts** on `moderate` (`26.62% → 42.86%`) and **+16.28 pts** on `challenging` (`25.58% → 41.86%`).
* Full per-question graded reports are archived in `results/`.

---

## System Architecture

```text
BIRD Train (6,537 queries, 56 DBs)
        │
        ▼
[Stage 1: 4-bit QLoRA SFT] ──► sft_ep1 (49.00% EX)
        │
        ▼
[Stage 2: Custom PyTorch GRPO Loop (src/train_grpo.py)]
   • Dual-adapter setup on 1× T4: trainable LoRA (`default`) + frozen SFT reference (`ref`)
   • Live SQLite execution reward (src/rewards.py): +1.0 exact match | +0.2 valid SQL | 0.0 crash
   • KL-regularized policy updates (`kl_beta=0.04`, `lr=1e-5`, `grad_accum=4`), skipping uniform-reward groups
        │
        ▼
   grpo_step40 (50.00% EX pass@1)
        │
        ▼
[Stage 3: vLLM Test-Time Scaling (src/eval_tts.py)]
   • Generate 1 greedy (T=0.0) + 7 sampled (T=0.7) candidates via vLLM + LoRA
   • Execute deduplicated candidates live on SQLite
   • 1-turn error repair on crashed greedy queries using exact SQLite error traces
   • Execution-guided majority voting (prefers non-empty consensus result sets)
        │
        ▼
   Final Engine: 53.60% EX | 97.20% Valid SQL
```

---

## Key Engineering Findings

1. **SFT Generalization Trade-Off (`sft_ep1` vs. `sft_ep2`):** Stopping SFT at Epoch 1 preserved stronger cross-database generalization on unseen BIRD Dev schemas compared to over-training into Epoch 2.
2. **RL Reward-Shaping Trade-Off (`grpo_step40` vs. `grpo_step80`):** Assigning `+0.2` for any syntactically valid execution and `+1.0` for exact match cleanly drove down schema hallucinations (`no_such_column`: `68 → 62 → 50`), but training past Step 40 made the policy slightly too conservative on `challenging` multi-table joins (`41.86% → 39.53% → 34.88%`). Step 40 hit the optimal accuracy/validity balance (`50.00% EX`) while keeping KL tightly bounded (`0.0026–0.0048`) across 80 steps.
3. **Prompt-Distribution Sensitivity + Test-Time Compute:** Increasing `sample_rows` from `1 → 2` at inference caused a slight dip in single-pass greedy EX (`50.00% → 48.80%`) due to train/test prompt shift, yet combining **execution-guided `Vote@8`** (with non-empty result-set preference) and **1-turn SQLite error repair** added **+4.80 pts EX** (`48.80% → 53.60%`) and **+11.00 pts Valid SQL** (`86.20% → 97.20%`) with zero retraining.

---

## Repository Structure

```text
sql-rl-engine/
├── src/
│   ├── schema.py        # SQLite DDL + sample-row schema serialization
│   ├── prompts.py       # Chat prompt templates & SQL extraction
│   ├── rewards.py       # Sandboxed SQLite execution & 3-tier execution reward
│   ├── train_grpo.py    # Custom PyTorch GRPO loop with dual-adapter KL penalty
│   ├── eval_vllm.py     # Batched vLLM LoRA generation & official BIRD EX grading
│   └── eval_tts.py      # Vote@8 execution consensus + 1-turn SQLite error repair
├── tests/               # Unit tests for schema, rewards, prompt parsing, and TTS voting
├── results/             # Archived 500-question graded JSON reports across all stages
└── requirements.txt
```

---

## Quickstart & Reproduction

### 1. Run Unit Tests Locally
```bash
pip install -r requirements.txt
python -m pytest -v
```

### 2. Run GRPO Post-Training (from SFT Adapter)
```bash
python -m src.train_grpo \
  --data_path /tmp/train.json \
  --db_root /tmp/train_databases \
  --sft_adapter_dir /tmp/adapters/ep1 \
  --output_dir /kaggle/working/grpo_qwen3b \
  --max_steps 80 \
  --grad_accum_steps 4 \
  --save_every 20 \
  --lr 1e-5 \
  --kl_beta 0.04
```

### 3. Benchmark Single-Pass (`eval_vllm.py`)
```bash
python -m src.eval_vllm generate \
  --data_path /tmp/official_bird_dev_500.jsonl \
  --db_root /tmp/dev_databases \
  --output_dir /kaggle/working/eval_grpo_500 \
  --sample_rows 1 \
  --adapter grpo_step40=/tmp/adapters/grpo_step40

python -m src.eval_vllm grade \
  --db_root /tmp/dev_databases \
  --pred_files /kaggle/working/eval_grpo_500/preds_grpo_step40.json
```

### 4. Benchmark Test-Time Scaling (`Vote@8` + 1-Turn Repair)
```bash
python -m src.eval_tts \
  --data_path /tmp/official_bird_dev_500.jsonl \
  --db_root /tmp/dev_databases \
  --adapter_dir /tmp/adapters/grpo_step40 \
  --output_dir /kaggle/working/eval_tts_500 \
  --sample_rows 2 \
  --num_samples 7 \
  --temperature 0.7
```