# Data Format

This project uses two lightweight JSONL formats: instruction-tuning examples and DPO preference pairs.

## Instruction JSONL

Each row contains:

- `id`: stable example id.
- `task`: `ORD` for Step Ordering or `ERR` for Error Correction.
- `messages`: chat-style prompt and answer messages.
- `answer`: structured gold answer.

For `ORD`, `answer` is a zero-based list of original step indices.

For `ERR`, `answer` is a boolean. In this project, `true` means the target step is correct and `false` means it contains an error.

See `examples/sample_instruction.jsonl`.

## Preference JSONL

Each row contains:

- `id`: stable preference id.
- `task`: `ORD` or `ERR`.
- `prompt`: prompt string ending with `ASSISTANT:\n`.
- `chosen`: preferred answer.
- `rejected`: dispreferred answer.
- `reward_name`: preference construction type.
- `chosen_reward` and `rejected_reward`: optional diagnostic metadata.

The preference rows are derived from structured labels instead of human preference annotation.

## Preference Types

`ordering_consistency_reward`

The chosen answer is the gold step order. The rejected answer is an incorrect order, such as original order or perturbed order.

`correction_reward`

The chosen answer matches the gold Error Correction label. The rejected answer flips the label.

`error_recall_boost_reward`

Additional Error Correction pairs for corrupted steps. These reduce missed-error false negatives after SFT.

`correct_step_preservation_reward`

Additional pairs for gold-correct steps that look parameter-rich or routine. These reduce false alarms where the model over-corrects a valid protocol step.

`stratified_correct_step_preservation_reward`

A capped and category-balanced preservation variant. It samples correct steps with features such as volume, time, reagent, container, temperature, and routine operation.
