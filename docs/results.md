# Results

## Evaluation Setup

The reported numbers are measured on a fixed held-out subset of:

- 300 Step Ordering (`ORD`) task instances
- 300 Error Correction (`ERR`) task instances

This is a development held-out subset, not a full official BioProBench benchmark submission.

## Main Metrics

| Task | Metric | Base | SFT | Best DPO |
| --- | ---: | ---: | ---: | ---: |
| Step Ordering | Pairwise Ordering Accuracy | 0.6827 | 0.8070 | 0.8090 |
| Step Ordering | Kendall Tau | 0.3654 | 0.6140 | 0.6179 |
| Step Ordering | Exact Match | 0.2194 | 0.2846 | 0.3048 |
| Step Ordering | Parsing Failures | 145/300 | 33/300 | 31/300 |
| Error Correction | Accuracy | 0.5533 | 0.6333 | 0.6533 |
| Error Correction | Precision | 0.5320 | 0.6515 | 0.6150 |
| Error Correction | Recall | 0.8867 | 0.5733 | 0.8200 |
| Error Correction | F1 | 0.6650 | 0.6099 | 0.7029 |

## Interpretation

SFT provides the main Step Ordering gain:

- Pairwise Ordering Accuracy improves from 0.6827 to 0.8070.
- Kendall Tau improves from 0.3654 to 0.6140.
- Parsing failures drop from 145/300 to 33/300.

DPO mainly improves Error Correction after SFT:

- SFT improves precision but hurts recall.
- DPO restores recall from 0.5733 to 0.8200.
- Error Correction F1 improves from SFT 0.6099 to 0.7029.

The best DPO recipe is best understood as a preference-composition improvement. It is a small but useful improvement over the strongest high-recall DPO variant, not a large benchmark breakthrough.

## Error Correction Trade-Off

The multi-round DPO experiments studied the trade-off between:

- false negatives: missed corrupted steps
- false positives: valid steps incorrectly flagged as erroneous

Correct-step preservation preferences reduce false positives, but too much preservation can make the model overly conservative and increase false negatives. The final recipe keeps strong error-recall pressure while using a capped and stratified preservation set.
