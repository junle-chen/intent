# Intent-Eval & Intent-OPSD

Code for **You Changed Your Mind, The Model Didn’t: Demystifying Intent in Multi-Turn Dialogue**.

## Installation

Install one environment for evaluation, training and serving:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --no-deps -r requirements.txt
```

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
Depth-study inputs are in `data/evaluation/k.json`;
training and validation pools are separate, under `data/training/`.

Database requires the [Spider SQLite assets](data/spider/README.md).
Code training requires the separate 500-source pool at
`data/training/code/train.json`. See the [data guide](data/README.md)
for asset preparation and input-file descriptions.

The examples below use **Qwen3-8B / Math**. Matched SFT reuses OPSD's Teacher
targets and Student histories, so run OPSD before its matched SFT control.

## Base

Start the Base model, using the `teacher` role to serve the original checkpoint:

```bash
python scripts/serve_model.py \
  --role teacher --model Qwen3-8B --gpus 0 --port 8000
```

For multi-turn evaluation, start the User Simulator in another terminal:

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

Recorded training GPU counts in `configs/experiments.json`:

| Model | Actions | Math | Code | Database |
|---|---:|---:|---:|---:|
| Qwen3-8B | 4 | 1 | 4 | 1 |
| Qwen2.5-7B-Instruct | 2 | 1 | 1 | 1 |
| Llama-3.1-8B-Instruct | 2 | 1 | 1 | 1 |
| Gemma-4-26B-A4B | 2 | 2 | 2 | 2 |

Service GPUs are additional. Math and Database use a separate Student service;
Gemma also needs it for Actions and Code. Other Actions/Code recipes use
Transformers generation and omit the Student service and `--student-port`.
The standard runner's default gate requires 76,000 MiB free per training GPU.
Matched SFT uses the same training GPU count as its paired OPSD run.

For Database admission, start the Teacher with
`--output-root runs/services/teacher`, then use `--domain database` and
`--teacher-provenance runs/services/teacher/provenance.json` in the admission
command. The record must identify that running Teacher on the same host.

Admission writes model-specific banks under `outputs/admission/`. Preserve them
along with training reports, histories and adapters for matched SFT. Reuse a bank
only with its matching model and revision. After changing admission code or
settings, use a fresh `--admission-root` when generating targets.

`experiments.json` preserves the recorded settings and checks admitted-source
counts. Fresh admission can produce a different cohort; use `intent.json` for a
new cohort or execution layout. Exact historical replay also needs the original
Teacher banks, saved trajectories and checkpoints.

</details>

## Matched SFT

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

For additional experiments, save only the changed settings in an inherited
configuration, for example `configs/seed43.json`:

```json
{
  "extends": "experiments.json",
  "training": {"seed": 43}
}
```

Run with `--spec configs/seed43.json --run-name seed43`. Outputs go to
`runs/seed43/<model>/<domain>/`. Use the same spec and that run's config directory
when deriving matched SFT. Reuse the same Teacher bank for seed/learning-rate
comparisons; the evaluation seed remains unchanged.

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
