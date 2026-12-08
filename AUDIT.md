
## 1. Unit tests

Command: `python -m pytest -q`
Result: 5 passed, 0 failed (Python 3.11)

- test_examples: the reference converter handles each input format, leap day 2024, and impossible dates.
- test_century_and_validation: two-digit year cutoff (49 -> 2049, 50 -> 1950), century leap years (2000 valid, 1900 invalid), month 13 is INVALID.
- test_rewards: exact match scores 1.0, partial credit is 0.2 per correct part, impossible dates and wrong INVALID answers score 0.
- test_dataset: the generator produces 600 rows with 600 unique prompts.
- test_reward_cannot_be_gamed (added in Phase 3): trailing text, always answering INVALID, wrong casing of INVALID, impossible dates, echoed input, other formats, and empty output all score 0.

We also checked all 600 rows of data/dates.csv against the reference converter and found no mismatches.

Limit: these tests use clean, hand-written strings. They do not test real model outputs, the training loop, or hyperparameters. All the bugs in Section 3 passed every unit test.

## 2. Independent agent audit

Reviewer: gemma4:26b-a4b
Date: 12/07/2026
Findings: Date parsing, leap years, and the two-digit year cutoff are correct.
Splitting train and held-out data by date prevents leakage.
num_generations=2 is very small for GRPO. This matches what we saw. For 93% of prompts both outputs got the same reward, so most steps gave no learning signal.
Partial credit gives 0.4 when two of three date parts are right. This is intended.
It claimed extra spaces break parsing and that US month/day order is untested. We checked both and they are wrong (spaces are handled, and 03/04/26 -> 2026-03-04 is tested.)
Changes made: None to the code. The num_generations issue is a known limitation. We kept the original setting.

## 3. Issues found during training

1. The reward scored the full 24-token output, so a correct date followed by extra text scored 0.
   Fix: score only the first line (src/rewards.py), the same as evaluate.py.

2. The default model, EleutherAI/pythia-70m, never produced a valid date. Reward was 0 on all 100 steps and the gradient was always 0.
   Fix: switched to Qwen/Qwen2.5-0.5B-Instruct, which is smaller than TinyLlama. Before training it scored 0.79 average reward and 74.5% exact match on the held-out set.

3. The generated code used a learning rate of 1e-5, ten times TRL's default of 1e-6. The model broke after its first update: reward was 0.475 at step 1, then the model wrote unrelated text and scored 0 for the rest of the run.
   Fix: set the learning rate to 1e-6 (scripts/train.py). The final run was stable, with reward rising from 0.61 to 0.85.

4. Saving checkpoints during training ran out of disk space on Scholar.
   Fix: save_strategy="no". The final model is still saved.

## 4. Adversarial checks

- Can a malformed date get partial credit? No. Partial credit requires a real calendar date in YYYY-MM-DD form. 2026-02-30 scores 0.
- Can extra text exploit the reward? No. Only the first line is scored, and text on the same line as the date scores 0.
- Is reward logged every step? Yes. Each log in logs/ has 100 reward entries.
- Do numeric dates use US month/day order? Yes. 03/04/26 becomes 2026-03-04.
- Are leap years and the century cutoff handled correctly? Yes in the code. The fine-tuned model itself still gets the cutoff wrong sometimes (2/10/52 -> 2052-02-10 instead of 1952-02-10). That is a model problem, not a code bug.
- Is INVALID case-sensitive? Yes. "Invalid" scores 0.

## 5. Held-out results

51 valid dates held out from training (split by date, seed 42):

| Model | Average reward | Exact match |
|---|---|---|
| Base | 0.79 | 74.5% |
| Fine-tuned | 0.94 | 90.2% |

Outputs: logs/eval_qwen_base.json, logs/eval_qwen_finetuned.json

## 6. Known gaps

- Impossible dates: the held-out set has none, so we tested 20 new ones separately (data/invalid_test.csv). Both models scored 0/20. The fine-tuned model writes the impossible date in ISO form (10/32/23 -> 2023-10-32) or changes it to a nearby real date (11/31/00 -> 2000-11-30). Likely cause: the model rarely wrote exactly INVALID during training, and near-misses like "Invalid" scored the same 0 as a wrong date, so there was nothing to learn from. Outputs: logs/eval_invalid_*.json
- Distribution shift: on 24 prompts in new formats (data/shift_test.csv), exact match went from 45.8% to 62.5%. Outputs: logs/eval_shift_*.json
- With 2 outputs per prompt, 93% of prompts had both outputs score the same, which gives GRPO no learning signal. More outputs per prompt would help.
- The reward only checks the first line, so the model never learned to stop after the date. Every training output ran to the 24-token limit.
