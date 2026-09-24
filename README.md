# Intent-Eval & Intent-OPSD

Code for **You Changed Your Mind, The Model Didn’t: Demystifying Intent in Multi-Turn Dialogue**.

## Installation

Install the shared evaluation, training and serving environment
(Python 3.12 on Linux x86_64):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install uv
uv pip install -r requirements.txt --overrides <(printf 'transformers==5.8.0\n')
```

`requirements.txt` lists direct dependencies and model-specific tokenizer/kernel
support; the installer resolves their dependencies automatically. The Transformers
override preserves the existing 5.8.0 runtime despite vLLM/compressed-tensors
metadata requiring `<5`; `pip check` reports those two known version conflicts.

Activate `.venv` in each terminal used below.
Install `tmux` for the experiment launchers.

Copy [.env.example](.env.example) to `.env` and fill in `HF_TOKEN` if your model
requires gated access:

```bash
cp -n .env.example .env
```

Commands load `.env` automatically; existing environment variables take precedence.

vLLM settings are under `serving` in
[configs/intent.json](configs/intent.json); see the
[configuration guide](configs/README.md#vllm-serving) for memory and batch settings.

## Dataset

Intent-Eval studies whether models follow the requirements that remain active
when a proposed change is accepted or rejected. Matched single-turn controls
help distinguish task difficulty and decision effects from multi-turn interaction.

**414 source tasks × 8 conditions = 3,312 evaluation instances per model:**
**1,656 single-turn + 1,656 multi-turn** in the main benchmark.

| Domain | Task | Source tasks | Single + multi instances |
|---|---|---:|---:|
| Actions | Tool calling | 104 | 832 |
| Code | Program synthesis | 100 | 800 |
| Database | SQL querying | 107 | 856 |
| Math | Mathematical reasoning | 103 | 824 |
| **Total** | | **414** | **3,312** |

### Single-turn controls

Each control provides the complete task in one user message, without a User
Simulator. Each row below contains **414 matched instances**.

| Condition | Input | File |
|---|---|---|
| Original | Original task stated directly | `data/evaluation/dataset.json` |
| Direct Revised | Revised task stated directly, without a proposal or decision | `data/single/revised.json` |
| Retained | Original task + change proposal + rejection, in one message | `data/single/withdraw.json` |
| Revised | Original task + change proposal + acceptance, in one message | `data/single/accept.json` |

The files under `data/single/` contain prompts; their reference answers are
resolved from the matching source in `data/evaluation/dataset.json`.

### Multi-turn conditions

Task requirements are disclosed gradually in a dialogue with the User Simulator.
All four conditions use `data/evaluation/dataset.json`, with **414 instances per
condition**. Only the final response is scored.

| Condition | Dialogue event | Runtime key | Input field |
|---|---|---|---|
| Original | Normal disclosure; no inserted event | `clean` | `shards` |
| Neutral | Two clarification messages; original requirement stays active | `neutral` | `conditions[0].neutral` |
| Retained | Change proposed and rejected; original requirement stays active | `discussed` | `conditions[0].discussed` |
| Revised | Same change proposed and accepted; revised requirement becomes active | `revision` | `conditions[0].revision` |

Original, Neutral and Retained use the original answer; Revised uses the revised
answer in `conditions[0].answer`. Select domains with `--domains`.
Depth-study inputs are in `data/evaluation/k.json`.

Training and validation task pools for **Actions, Math and Database** are included
under `data/training/`. The full Code training file exceeds GitHub's per-file size
limit for regular Git repositories, so we provide a
[Code training example](data/training/code/train_sample.json). Database additionally requires the
[Spider SQLite assets](data/spider/README.md). See the [data guide](data/README.md)
for details.

The examples below use **Qwen3-8B / Math**. Matched SFT reuses OPSD's Teacher
targets and Student histories, so run OPSD before its matched SFT control.

## Base

Start the Base model, using the `teacher` role to serve the original checkpoint:

```bash
python scripts/serve_model.py \
  --role teacher --model Qwen3-8B --gpus 0 --port 8000
```

The User Simulator uses `Qwen/Qwen3.6-27B`, as specified in the configuration.
For multi-turn evaluation, start it in another terminal:

```bash
python scripts/serve_model.py \
  --role user --gpus 2 --port 8040
```

Evaluate:

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode multi \
  --model Qwen/Qwen3-8B --base-url http://127.0.0.1:8000 \
  --domains math \
  --output-root runs/base/qwen3-8b/math
```

For single-turn evaluation, only the Base service is needed:

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode single \
  --model Qwen/Qwen3-8B --base-url http://127.0.0.1:8000 --domains math \
  --output-root runs/base/qwen3-8b/math/single
```

Each mode runs its four conditions. Remove `--domains math` to evaluate all
domains. Single-turn answers use a 1,000-token budget; multi-turn answers use
4,096 tokens. Code scoring requires the requested callable interface.

### API models

To evaluate a model through an OpenAI-compatible Chat Completions API, fill in
`INTENT_BASE_URL` (API root without `/v1`) and `INTENT_API_KEY` in `.env`, then use
the provider's model name:

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode single \
  --api-mode openai --model your-model-name \
  --domains math --output-root runs/api/math/single
```

`--base-url` overrides the address in `.env` when supplied.
For multi-turn evaluation, use `--mode multi` and keep the User Simulator running
as above. No local Assistant service is needed. A remote User Simulator can be
selected with `--user-model` and `--user-api-mode openai`; set its
`INTENT_USER_BASE_URL` and `INTENT_USER_API_KEY` in `.env`.
For reasoning APIs that require `max_completion_tokens`, use
`--api-mode openai_reasoning`.

## Intent-OPSD

Teacher and Student share the same base checkpoint. Teacher stays frozen;
Student learns a LoRA adapter. The `teacher` service prepares targets, while the
`student` service uses the updated adapter during training.

With the Base/Teacher and User services running, prepare Teacher targets:

```bash
python scripts/intent_opsd.py admit --spec configs/experiments.json \
  --model Qwen3-8B --domain math --teacher-url http://127.0.0.1:8000
```

Stop the Base/Teacher service to free GPU 0 and keep the User running.
Training computes Teacher predictions internally with the Student adapter disabled.
Start the Student service in another terminal:

```bash
python scripts/serve_model.py \
  --role student --model Qwen3-8B --domain math --gpus 1 --port 8060
```

Train and evaluate:

```bash
python scripts/intent_opsd.py run --spec configs/experiments.json \
  --model Qwen3-8B --domain math \
  --train-gpus 0 \
  --user-port 8040 --assistant-port 8050 --student-port 8060
```

Keep the User and Student running until training and paired Base/OPSD evaluation
finish. Outputs are saved to `runs/qwen3-8b/math/`.

<details>
<summary>Other models and domains</summary>

Start a Student service for Math, Database, and all Gemma runs.
For other Actions/Code runs, omit the Student service and `--student-port`.

For Database, start the Teacher with a startup record:

```bash
python scripts/serve_model.py --spec configs/experiments.json \
  --role teacher --model Qwen3-8B --gpus 0 --port 8000 \
  --output-root runs/services/teacher
```

Then prepare targets in another terminal on the same host:

```bash
python scripts/intent_opsd.py admit --spec configs/experiments.json \
  --model Qwen3-8B --domain database --teacher-url http://127.0.0.1:8000 \
  --teacher-provenance runs/services/teacher/provenance.json
```

</details>

## Matched SFT

Keep the corresponding OPSD Teacher bank (`outputs/admission/`), training reports,
saved histories and adapter checkpoints for matched SFT.

After OPSD completes, stop the manually started Student and User services.
Derive the matched configuration from the saved OPSD run:

```bash
python scripts/intent_opsd.py sft-config --spec configs/experiments.json \
  --opsd-config-dir runs/qwen3-8b/math/configs \
  --output-root runs/sft
```

This creates `matched_sft.json` in the OPSD configuration directory, linking SFT
to the saved OPSD histories, Teacher targets and training settings. Pass this
generated configuration to `--matrix`:

```bash
python scripts/run_matched_sft.py \
  --matrix runs/qwen3-8b/math/configs/matched_sft.json \
  --model Qwen3-8B --domain math --phase train --gpus 0
```

Evaluate the SFT model; this command manages its own User and Assistant services:

```bash
python scripts/run_matched_sft.py \
  --matrix runs/qwen3-8b/math/configs/matched_sft.json \
  --model Qwen3-8B --domain math --phase evaluate \
  --assistant-gpu 0 --user-gpu 2 --assistant-port 8050 --user-port 8040
```

SFT outputs are saved to `runs/sft/Qwen3-8B/math/`. For both trained methods,
results and paired Base comparisons are in `evaluation/formal/summary.json` and
`evaluation/formal/vs_base.json` under their run directories.
SFT validation histories are derived automatically from saved OPSD records.
Gemma's matched SFT omits Validation; the other three models retain it.

## Other experiments

Use the same evaluation command with `--mode accumulation` or `--mode persistence`:

| Mode | Conditions and cohort |
|---|---|
| `accumulation` | Original at `k=0`, then Neutral/Retained at `k=1..4`; fixed 372-source cohort in `data/evaluation/k_endpoint_distinct_task_ids.txt` |
| `persistence` | Retained/Revised at `k=0`, followed by `k=1..4` Neutral blocks; all 414 sources |

Each mode runs its own baseline. Compare changes within the same model, domain
and cohort.

Use `configs/experiments.json` to run the paper's experiments. It automatically
loads the shared configuration from `configs/intent.json`.

Derive matched SFT from the corresponding OPSD run's config directory, as shown above.

`extends` is relative to the config file; nested objects merge, while scalar
values and lists replace inherited values. For a new model, extend `intent.json`
with its `models` entry (`slug`, `model`, `revision`) and domain execution settings.
Pass that spec to serving, admission and training; a new checkpoint needs its own
Teacher admission. Evaluation-only additions need just a model endpoint and a
separate output root.

## Common arguments

GPU IDs start at **0**. Each service and training process can select its own GPUs.

| Argument | Meaning |
|---|---|
| `--gpus` / `--train-gpus` | GPU IDs, e.g. `0` or `0,1`. Use `--gpus` for serving and SFT training; `--train-gpus` for OPSD. Multi-GPU serving uses tensor parallelism. |
| `--assistant-gpu` / `--user-gpu` | Assistant and User GPU IDs during SFT evaluation. |
| `--role` | Service to launch: `user`, `teacher` (original checkpoint), or `student` (LoRA-enabled). |
| `--model` | Config key for serving/training, e.g. `Qwen3-8B`; served API model name for evaluation, e.g. `Qwen/Qwen3-8B`. |
| `--api-mode` / `--user-api-mode` | Evaluation request format: `openai` for compatible Chat Completions APIs, `openai_reasoning` for reasoning APIs, or `vllm` for local services (default). |
| `--spec` | Configuration file, e.g. `configs/experiments.json` for the recorded experiment settings. |
| `--mode` | Evaluation protocol: `single`, `multi`, `accumulation`, or `persistence`. |
| `--domain` / `--domains` | One training domain, or evaluation domains such as `--domains math code`. Choices: `actions`, `code`, `database`, `math`. |
| `--port` | Port for the model service being launched. |
| `--base-url` / `--user-base-url` / `--teacher-url` | Assistant, User or Teacher endpoint for the corresponding command; use the service root without `/v1`. |
| `--assistant-port` / `--user-port` / `--student-port` | Ports used by experiment launchers; match the corresponding services. `--student-port` is for OPSD. |
| `--phase` | Run stage. OPSD defaults to `all` (quick check, training and evaluation); SFT examples use `train` and `evaluate`. |
| `--output-root` | Result directory for evaluation; SFT output directory in `sft-config`; optional startup record directory in `serve_model.py`. |
| `--opsd-config-dir` / `--matrix` | Saved OPSD configuration directory, and the SFT experiment configuration (`matched_sft.json`) generated from it. |
| `--run-name` | Optional experiment group under `runs/`, useful for additional seeds or settings. |
| `--workers` | Number of concurrent evaluation tasks (default: 4); adjust to the model service's capacity. |

Use each script's `--help` for its complete argument list.

## Repository

| Path | Contents |
|---|---|
| [src/](src/README.md) | Shared implementation and dependencies |
| [src/evaluation/](src/evaluation/README.md) | Single/multi-turn evaluation and analysis |
| [src/opsd/](src/opsd/README.md), [baseline/](baseline/README.md) | Intent-OPSD and matched SFT |
| [tasks/](tasks/README.md), [prompts/](prompts/README.md) | Domain verifiers and prompts |
| [scripts/](scripts/README.md), [configs/](configs/README.md) | Experiment entrypoints and shared configuration |
| [data/](data/README.md) | Frozen experiment inputs and asset setup instructions |

Generated outputs stay in ignored `runs/` and `outputs/` directories.
This project builds on [Microsoft's Lost in Conversation codebase](https://github.com/microsoft/lost_in_conversation).
The upstream copyright and [MIT license](LICENSE) are retained.
