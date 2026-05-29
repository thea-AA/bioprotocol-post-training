# BioProBench Protocol Reasoning Post-Training

Post-training pipeline for biological protocol reasoning with BioProBench, focusing on:

- Step Ordering (`ORD`)
- Error Correction (`ERR`)

The project converts BioProBench task instances into instruction-tuning data and DPO-style preference pairs, then evaluates structured protocol reasoning with ordering and correction metrics.

## Highlights

- Built SFT and DPO data pipelines for BioProBench `ORD` and `ERR` tasks.
- Fine-tuned `Qwen/Qwen3-4B-Instruct-2507` with QLoRA SFT.
- Constructed chosen/rejected preference pairs for ordering consistency, correction accuracy, error recall, and correct-step preservation.
- Ran multi-round DPO experiments to study the recall / false-positive trade-off in Error Correction.
- Implemented automatic evaluation for Pairwise Ordering Accuracy, Kendall Tau, Edit Distance, Accuracy, F1, and Parsing Failure Rate.

## Results

Results below are measured on a held-out subset of `300 ORD + 300 ERR` BioProBench task instances. They are not full official BioProBench benchmark results.

| Task | Metric | Base | SFT | Best DPO |
| --- | ---: | ---: | ---: | ---: |
| Step Ordering | Pairwise Ordering Accuracy | 0.6827 | 0.8070 | 0.8090 |
| Step Ordering | Kendall Tau | 0.3654 | 0.6140 | 0.6179 |
| Step Ordering | Parsing Failures | 145/300 | 33/300 | 31/300 |
| Error Correction | Accuracy | 0.5533 | 0.6333 | 0.6533 |
| Error Correction | F1 | 0.6650 | 0.6099 | 0.7029 |

Main observations:

- SFT provides most of the Step Ordering improvement and greatly reduces malformed structured outputs.
- DPO mainly improves Error Correction by recovering recall after SFT, while controlling false positives through correct-step preservation preferences.
- The best DPO recipe is a marginal improvement over the strongest high-recall DPO variant, not a large benchmark breakthrough.

## Repository Structure

```text
configs/
  sft_qwen3_4b.yaml                       # Reference SFT configuration
  dpo_qwen3_4b.yaml                       # Reference DPO and preference configuration
  eval_qwen3_4b.yaml                      # Reference evaluation configuration
examples/
  sample_instruction.jsonl                # Minimal instruction data examples
  sample_preference.jsonl                 # Minimal chosen/rejected examples
docs/
  data_format.md                          # Instruction and preference schemas
  results.md                              # Public held-out subset result summary
scripts/
  prepare_hf_ord_err_data.py              # Build ORD/ERR instruction JSONL from the HF dataset
  build_qwen3_preference_pairs.py         # Base ordering/correction preference pairs
  build_recall_balanced_dpo_preferences.py
  build_preservation_dpo_preferences.py
  build_stratified_dpo_preferences.py     # Stratified DPO preference construction
  train_sft_lora.py                       # QLoRA/LoRA SFT trainer
  train_dpo_lora.py                       # QLoRA DPO trainer
  evaluate_sft_sample.py                  # Structured generation evaluator
  analyze_qwen3_eval.py                   # Strict all-case and confusion analysis
  analyze_err_false_positives.py          # Error Correction FP/FN analysis
```

Generated data, adapters, logs, and cluster-specific scripts are intentionally excluded from this public repository.

See `docs/data_format.md` for JSONL schemas and `docs/results.md` for the public result summary.

## Data Preparation

```bash
python scripts/prepare_hf_ord_err_data.py \
  --train_per_task 1000 \
  --eval_per_task 300 \
  --train_out data/qwen3/ord_err_train.jsonl \
  --eval_out data/qwen3/ord_err_eval_300.jsonl \
  --manifest_out data/qwen3/manifest.json
```

## SFT

```bash
python scripts/train_sft_lora.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --train_file data/qwen3/ord_err_train.jsonl \
  --output_dir outputs/sft_qwen3_4b_ord_err \
  --max_seq_length 2048 \
  --num_train_epochs 1 \
  --learning_rate 2e-4 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --load_in_4bit
```

## DPO

```bash
python scripts/build_stratified_dpo_preferences.py \
  --instruction_file data/qwen3/ord_err_train.jsonl \
  --error_repeat 2 \
  --hard_error_repeat 0 \
  --preservation_quotas volume=45,routine_operation=40,reagent_or_buffer=35,container_or_device=30,time=25,temperature=12,concentration_or_size=10,speed_or_pressure=3,other=0 \
  --out data/qwen3/ord_err_preference_pairs_train_stratified.jsonl \
  --manifest_out data/qwen3/preference_manifest.json

python scripts/train_dpo_lora.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --sft_adapter_dir outputs/sft_qwen3_4b_ord_err \
  --preference_file data/qwen3/ord_err_preference_pairs_train_stratified.jsonl \
  --output_dir outputs/dpo_qwen3_4b_ord_err \
  --max_length 2048 \
  --max_prompt_length 1536 \
  --num_train_epochs 1 \
  --learning_rate 5e-6 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --beta 0.1 \
  --load_in_4bit
```

## Evaluation

```bash
python scripts/evaluate_sft_sample.py \
  --model_name Qwen/Qwen3-4B-Instruct-2507 \
  --adapter_dir outputs/dpo_qwen3_4b_ord_err \
  --eval_file data/qwen3/ord_err_eval_300.jsonl \
  --out_dir reports/eval_dpo_300 \
  --per_task_limit 300 \
  --max_new_tokens 256 \
  --load_in_4bit
```

## Notes

- BioProBench is a public benchmark dataset. This repository does not vendor the full dataset.
- The reported numbers are from a fixed held-out subset used for development and ablation.
- Adapter checkpoints and raw experiment logs are excluded to keep the repository lightweight.
