# Matched SFT baseline

| File | Purpose |
|---|---|
| [opsd4_matched_sft/train.py](opsd4_matched_sft/train.py) | Reconstructs the paired OPSD run's update/rank/source order and invokes final-answer-only SFT with those optimizer blocks. |
| [__init__.py](__init__.py), [opsd4_matched_sft/__init__.py](opsd4_matched_sft/__init__.py) | Python package markers. |

The control reuses a completed OPSD run's Teacher targets and Student histories.
[scripts/run_matched_sft.py](../scripts/run_matched_sft.py) handles preparation,
training and evaluation; [src/opsd/train_teacher.py](../src/opsd/train_teacher.py)
provides the underlying SFT trainer. See the
[matched SFT workflow](../README.md#matched-sft) for commands.
