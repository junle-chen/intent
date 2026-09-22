# Experiment configurations

| File | Purpose |
|---|---|
| [intent.json](intent.json) | Shared model revisions, User Simulator, data paths, method defaults, vLLM serving and evaluation settings; the starting point for new experiments. |
| [experiments.json](experiments.json) | Inherits `intent.json` and specifies the paper's model/domain experiment settings. |

Use `--spec configs/experiments.json` for the paper's model/domain recipes.
Shared settings are inherited from `intent.json`.

`extends` resolves relative to the configuration file. Nested objects merge;
scalar values and lists replace inherited values. The loader is
[src/config.py](../src/config.py). Model/domain execution settings are resolved
by [scripts/intent_opsd.py](../scripts/intent_opsd.py).

Machine-specific `*.local.json` files are optional and excluded from publication.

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
