# Intent-OPSD and shared SFT components

Start experiments through [scripts/intent_opsd.py](../../scripts/intent_opsd.py).
This package supplies the components called by the experiment launchers.

| File | Purpose |
|---|---|
| [train.py](train.py) | Main OPSD training loop, including condition scheduling and Student updates. |
| [objective.py](objective.py) | Teacher message construction, token-level targets and distillation losses. |
| [rollout.py](rollout.py) | Builds training trajectories and encodes their continuations. |
| [vllm_rollout.py](vllm_rollout.py) | Generates Student trajectories through vLLM and publishes updated LoRA adapters. |
| [resumable_checkpoint.py](resumable_checkpoint.py) | Adds training checkpoint save/restore support to the trainer entrypoint. |
| [train_teacher.py](train_teacher.py) | Shared Teacher-target/history SFT trainer, invoked by the matched SFT baseline. |
| [history_sft.py](history_sft.py) | Converts Student histories into SFT examples and validation inputs. |
| [decision_sft.py](decision_sft.py) | Builds decision-prefix supervision examples used by shared SFT helpers and optional training controls. |
| [task_views.py](task_views.py) | Renders the effective task and proposal/decision text for training and admission. |
| [database_admission.py](database_admission.py) | Prepares Database candidates and verifies Teacher-generated SQL in both answer states. |
| [admission_evidence.py](admission_evidence.py) | Validates the correspondence between Teacher targets, source tasks and admission records. |
| [__init__.py](__init__.py) | Python package marker. |

Teacher and Student share the base checkpoint: Teacher remains frozen while
Student updates its LoRA adapter. Despite its filename, `train_teacher.py`
provides SFT training, including the [matched control](../../baseline/README.md).

Database admission applies the reviewed SQL corrections and checks actual query
results before selecting Teacher targets. This determines the admitted cohort.
