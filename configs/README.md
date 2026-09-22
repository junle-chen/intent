# Experiment configurations

| File | Purpose |
|---|---|
| [intent.json](intent.json) | Shared model revisions, User Simulator, data paths, method defaults, vLLM serving and evaluation settings; the starting point for new experiments. |
| [experiments.json](experiments.json) | Inherits `intent.json` and specifies the recorded model/domain recipes, GPU layouts, admitted-source counts and validation settings. |

Use `experiments.json` for the recorded experiment recipes. For an additional
seed or learning rate, create a small inherited configuration containing only
the changed settings; see [Other experiments](../README.md#other-experiments).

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
| `defaults` | Shared context limit (`max_model_len`: 32768) and manual-service memory fraction (`gpu_memory_utilization`: 0.9). |
| `student` | Student sequence limit (`max_num_seqs`: 128) and batch token budget (`max_num_batched_tokens`: 65536). |
| `evaluation` | Automatic-service memory fraction (0.92), default/User sequence limit (64), Assistant sequence limit (`assistant_max_num_seqs`: 96) and batch token budget (65536). |

Profile values override `defaults`. Student context length still follows the
training domain's `max_length`; a model/domain `student_vllm_max_num_seqs` setting
takes precedence over the shared Student default. GPU IDs and ports remain
command-line choices. `serve_model.py --gpu-memory-utilization` overrides its
configured memory fraction.

For example, an inherited configuration can lower memory use for both manual
and automatic services:

```json
{
  "extends": "experiments.json",
  "serving": {
    "defaults": {"gpu_memory_utilization": 0.85},
    "evaluation": {"gpu_memory_utilization": 0.85}
  }
}
```

Pass the same `--spec` to `serve_model.py` and `intent_opsd.py` when using an
override. Matched SFT inherits the serving settings saved with its paired OPSD
evaluation configuration. Use a new run name when changing settings.
