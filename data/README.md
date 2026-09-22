# Experiment inputs

Training and evaluation read these frozen inputs directly.

| Input | Purpose |
|---|---|
| [evaluation/dataset.json](evaluation/dataset.json) | Main benchmark: 414 source tasks with their multi-turn conditions and reference answers. |
| [evaluation/k.json](evaluation/k.json) | Depth-study inputs for the same 414 sources. |
| [evaluation/k_endpoint_distinct_task_ids.txt](evaluation/k_endpoint_distinct_task_ids.txt) | Fixed 372-source Accumulation cohort; Persistence uses all 414 sources. |
| [single/revised.json](single/revised.json) | Direct Revised single-turn prompts. |
| [single/withdraw.json](single/withdraw.json) | Retained single-turn prompts. |
| [single/accept.json](single/accept.json) | Revised single-turn prompts. |
| [training/](training/README.md) | Source-task pools for training and validation, plus Database SQL corrections. |

The single-turn controls obtain their reference answers from the canonical
benchmark. See the [evaluation file guide](evaluation/README.md) and
[root workflow](../README.md) for condition definitions and commands.

## External assets

The [Code training sample](training/code/train_sample.json) contains one unchanged
MBPP task from the 500-source training pool, including its requirement shards,
reference code, tests and Neutral/Retained/Revised conditions. It is provided
for inspection only; the experiment configuration still requires the full pool.

- Download and place the Spider test-suite database variants under
  `spider/databases/`; see [Spider setup](spider/README.md).
- Place the separate 500-source Code training pool at `training/code/train.json`.
  The `code-training.tar.gz` asset contains this path; a public download link
  has not yet been supplied.
- Obtain the model/tokenizer revisions in [configs/intent.json](../configs/intent.json)
  from their model providers.

Teacher admission creates model-specific targets and records in
`outputs/admission/`. The repository includes candidate task pools, not the
paper's generated Teacher banks. Preserve generated inputs with training histories
and adapters for the paired OPSD and matched SFT runs.
