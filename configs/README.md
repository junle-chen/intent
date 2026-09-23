# Experiment configurations

| File | Purpose |
|---|---|
| [intent.json](intent.json) | Shared model revisions, User Simulator, data paths, method defaults, vLLM serving and evaluation settings; the starting point for new experiments. |
| [experiments.json](experiments.json) | Inherits `intent.json` and specifies the paper's model/domain experiment settings. |

Use `configs/experiments.json` to run the paper's experiments. It automatically
loads the shared configuration from `configs/intent.json`.

`extends` resolves relative to the configuration file. Nested objects merge;
scalar values and lists replace inherited values. The loader is
[src/config.py](../src/config.py). Model/domain execution settings are resolved
by [scripts/intent_opsd.py](../scripts/intent_opsd.py).

Machine-specific `*.local.json` files are optional and excluded from publication.

## Teacher data and historical reproduction

`experiments.json` preserves the recorded settings and checks admitted-source
counts. Fresh Teacher admission can select a different cohort, so it does not
guarantee identical historical scores. Replaying a historical run also requires
its original Teacher bank, saved trajectories and checkpoints.

Reuse a Teacher bank only with its matching model and revision. After changing
admission code or settings, generate targets in a fresh `--admission-root`.
Use `intent.json` as the starting point for a new cohort or execution layout.

## vLLM serving

The `serving` section controls engine settings for manual services and the
automatic services used by paired OPSD/matched SFT evaluation:

| Section | Settings |
|---|---|
| `defaults` | Shared service settings. |
| `student` | Student service overrides. |
| `evaluation` | Services launched during paired evaluation. |

Profile values override `defaults`. Student context length still follows the
training domain's `max_length`; a model/domain `student_vllm_max_num_seqs` setting
takes precedence over the shared Student default. GPU IDs and ports remain
command-line choices. `serve_model.py --gpu-memory-utilization` overrides its
configured memory fraction.

Pass the same `--spec` to `serve_model.py` and `intent_opsd.py` when using an
override. Matched SFT inherits the serving settings saved with its paired OPSD
evaluation configuration. Use a new run name when changing settings.
