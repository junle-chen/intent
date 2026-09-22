# Evaluation implementation

Use [scripts/run_evaluation.py](../../scripts/run_evaluation.py) for the complete
condition panels described in the [root README](../../README.md).

| File | Purpose |
|---|---|
| [run.py](run.py) | Executes multi-turn and depth-study trajectories, inserts condition events, calls the User Simulator and scores final responses. |
| [single_turn.py](single_turn.py) | Runs fully specified single-turn controls with their corresponding reference answers. |
| [summarize.py](summarize.py) | Aggregates accuracy, answer-state adoption and runtime diagnostics by domain, condition and depth. |
| [compare.py](compare.py) | Checks run/cohort compatibility and computes paired comparisons and uncertainty estimates. |
| [compact_log.py](compact_log.py) | Produces readable conversation views from detailed trajectory records. |
| [__init__.py](__init__.py) | Python package marker. |

Task verifiers live in [tasks/](../../tasks/README.md); input-file roles are
listed in [data/evaluation/](../../data/evaluation/README.md).
