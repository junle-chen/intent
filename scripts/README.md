# Experiment entrypoints

Start with the [root README](../README.md) for installation and complete commands.
Run these scripts from the repository root.

| File | Purpose |
|---|---|
| [serve_model.py](serve_model.py) | Starts a User Simulator, frozen Base/Teacher, or LoRA-enabled Student service using the configuration's `serving` settings. |
| [run_evaluation.py](run_evaluation.py) | Launches single-turn, multi-turn, Accumulation and Persistence evaluation from the shared configuration. |
| [intent_opsd.py](intent_opsd.py) | Main OPSD launcher: prepares Teacher admission, resolves experiment configurations, runs training/evaluation and derives matched SFT configurations. |
| [run_matched_sft.py](run_matched_sft.py) | Prepares, trains and evaluates the SFT control paired with a completed OPSD run. |
| [admit_intent_opsd.py](admit_intent_opsd.py) | Keeps Actions/Math/Code sources only when the frozen Teacher produces correct answers in both original and revised states, and saves the verified targets. |
| [run_database_opsd.py](run_database_opsd.py) | Coordinates Database snapshots, database assets, training and paired evaluation through the shared OPSD trainer. |
| [train_opsd.py](train_opsd.py) | Invokes the OPSD trainer, enabling checkpoint save/resume support when configured. |
| [evaluate_opsd.py](evaluate_opsd.py) | Evaluates a trained adapter and its paired Base model under the same protocol. |

Use the first four scripts for the documented workflow. The remaining scripts
are lower-level entrypoints used by the launchers. Generated files go to `runs/`
or `outputs/` rather than this directory.

Teacher admission is needed when preparing targets for a new model/cohort;
an existing verified bank can be reused. The same `intent_opsd.py admit` command
routes Database to its SQL-specific preparation and verification implementation.
