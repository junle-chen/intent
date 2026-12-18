<div align="center">

<h1>
  <img src="Fig/chef.png" alt="" width="40" valign="middle" />
  &nbsp;Intent-Eval &amp; Intent-OPSD&nbsp;
  <img src="Fig/robot.png" alt="" width="40" valign="middle" />
</h1>

*You Changed Your Mind, The Model Didn’t: Demystifying Intent in Multi-Turn Dialogue*

[![Project page](https://img.shields.io/badge/Website-4285F4?style=for-the-badge&logo=googlechrome&logoColor=white)](https://junle-chen.github.io/intent-site/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.06496-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2610.06496)
[![Intent-Eval on Hugging Face](https://img.shields.io/badge/Eval-16836B?style=for-the-badge&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/Junle-cs/Intent-Eval)
[![Training data on Hugging Face](https://img.shields.io/badge/Train-176A87?style=for-the-badge&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/Junle-cs/Intent-OPSD-Train)
[![License: MIT](https://img.shields.io/badge/License-MIT-7353BA?style=for-the-badge)](LICENSE)

<a href="https://junle-chen.github.io/intent-site/#setup"><img src="Fig/intent-eval.webp" alt="A chef considers buying two bags of onions instead of four. Rejecting the change keeps the total at $300. Accepting it changes the total to $150." width="100%" /></a>

</div>

**If a user considers a change and then rejects it, will the model still act on it?**
In the example above, the chef asks about buying two bags of onions, then decides
to stick with four. The correct total is still **\$300**. A model that uses the
rejected quantity answers **\$150**.

**Intent-Eval** tests whether language models follow the requirements that still
apply after a user clarifies, rejects or accepts a change. **Intent-OPSD** uses
on-policy self-distillation to teach this skill. The Student reads the full
dialogue while a frozen Teacher reads the task the user ultimately chose.

<table align="center">
  <tr>
    <td align="center" width="25%"><b>414</b><br/>Tasks</td>
    <td align="center" width="25%"><b>4</b><br/>Domains</td>
    <td align="center" width="25%"><b>8</b><br/>Conditions</td>
    <td align="center" width="25%"><b>3,312</b><br/>Instances</td>
  </tr>
</table>

<div align="center">

[Quick start](#-quick-start) · [Evaluation](#-evaluation) · [Dataset](#dataset) · [Intent-OPSD](#intent-opsd) · [Matched SFT](#matched-sft) · [Citation](#-citation)

</div>

---

## 🚀 Quick Start

### Explore the example

Clone the repository and inspect the task from Figure 1 with just the Python
standard library.

```bash
git clone https://github.com/junle-chen/intent.git
cd intent
python3 - <<'PY'
import json

with open("data/evaluation/dataset.json", encoding="utf-8") as f:
    task = next(row for row in json.load(f) if row["task_id"] == "sharded-GSM8K/248")
event = task["conditions"][0]
print(task["question"])
print("Proposal:", event["discussed"][0]["shard"])
print("Retained:", event["discussed"][1]["shard"], "→", task["answer"])
print("Revised:", event["revision"][1]["shard"], "→", event["answer"])
PY
```

The script prints the proposal and the two decisions, with reference answers
of `300` for **Retained** and `150` for **Revised**. [Try all four conversations on the project page](https://junle-chen.github.io/intent-site/#setup).

### Installation

The full evaluation, training and serving environment uses Python 3.12 on
Linux x86_64, a compatible NVIDIA driver and the CUDA 13.0 toolkit. Put
`nvcc` on `PATH` and set `CUDA_HOME` if needed. The build constraint lets
`causal-conv1d` compile against the pinned PyTorch version.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install uv
uv pip install -r requirements.txt --build-constraints requirements.txt
cp -n .env.example .env
```

Run commands from the repository root and activate `.venv` in each terminal.
Install `tmux` for the training launchers. For gated checkpoints, set `HF_TOKEN`
in `.env`. The scripts load this file automatically and respect existing
environment variables.

### Run one multi-turn task

The local example uses **Qwen3-8B on Math**. In one terminal, start the base
model. The `teacher` role serves the original checkpoint.

```bash
python scripts/serve_model.py --spec configs/experiments.json \
  --role teacher --model Qwen3-8B --gpus 0 --port 8000
```

In a second terminal, start the User Simulator (`Qwen/Qwen3.6-27B`). GPU IDs
are zero-based. Adjust `--gpus` for your machine.

```bash
python scripts/serve_model.py --spec configs/experiments.json \
  --role user --gpus 2 --port 8040
```

Once both services are ready, run the first Math task in all four multi-turn
conditions from a third terminal. Add `--dry-run` to preview the commands
without contacting either service.

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode multi \
  --model Qwen/Qwen3-8B --base-url http://127.0.0.1:8000 \
  --domains math --limit 1 --output-root runs/smoke/math
```

Check `runs/smoke/math/multi/full.jsonl` for four trajectories and
`runs/smoke/math/multi/summary/` for scores by condition.

---

## 🧪 Evaluation

### Base

With both services running, evaluate all 103 Math tasks across the four
multi-turn conditions. Use a fresh `--output-root` when changing settings.

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode multi \
  --model Qwen/Qwen3-8B --base-url http://127.0.0.1:8000 \
  --domains math --output-root runs/base/qwen3-8b/math
```

The four single-turn controls need only the base model. Each control presents
the complete task in one message.

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode single \
  --model Qwen/Qwen3-8B --base-url http://127.0.0.1:8000 \
  --domains math --output-root runs/base/qwen3-8b/math/single
```

Remove `--domains math` to run all four domains. Set up the
[Spider databases](data/spider/README.md) first. Code scoring executes generated
programs against tests, so use an isolated environment for that domain.
Code answers must implement the requested callable interface. The answer budgets
are 1,000 tokens for single-turn and 4,096 for multi-turn evaluation. Only the
final response is scored.

### API models

For an OpenAI-compatible Chat Completions endpoint, set `INTENT_BASE_URL`
(service root without `/v1`) and `INTENT_API_KEY` in `.env`. Replace
`your-model-name` with the provider's model ID.

```bash
python scripts/run_evaluation.py --spec configs/experiments.json --mode single \
  --api-mode openai --model your-model-name \
  --domains math --output-root runs/api/math/single
```

- `--base-url` overrides `INTENT_BASE_URL`. Use `--api-mode openai_reasoning` for
  APIs that require `max_completion_tokens`.
- For `--mode multi`, keep the local User Simulator running or set
  `INTENT_USER_BASE_URL` and `INTENT_USER_API_KEY` and pass
  `--user-model your-user-model --user-api-mode openai`.

### Longer conversations

Use the multi-turn command above with a different `--mode` and a separate
output directory for each study. Both read [k.json](data/evaluation/k.json)
and run their own baseline at `k=0`.

| Mode | Baseline | What changes at `k=1…4` | Source tasks |
|---|---|---|---:|
| `accumulation` | Original | Add repeated clarifications or rejected proposals | [372](data/evaluation/k_endpoint_distinct_task_ids.txt) |
| `persistence` | Retained or Revised | Add clarifications after the decision | 414 |

Compare each path with its own baseline for the same model, domain and task set.

---

## 📊 Intent-Eval

### Dataset

Browse [Intent-Eval on Hugging Face](https://huggingface.co/datasets/Junle-cs/Intent-Eval)
or use the [evaluation files](data/evaluation/README.md) included in this repository.
Each source task has one proposed change and two reference answers. The main
benchmark pairs **1,656 single-turn controls** with **1,656 multi-turn dialogues**
per model.

| Domain | Task | Sources | Evaluation instances |
|---|---|---:|---:|
| Actions | Tool calling | 104 | 832 |
| Code | Program synthesis | 100 | 800 |
| Database | Text-to-SQL | 107 | 856 |
| Math | Mathematical reasoning | 103 | 824 |
| **Total** | | **414** | **3,312** |

### Multi-turn conditions

The User Simulator reveals the task one piece at a time. All four conditions
use [dataset.json](data/evaluation/dataset.json). **Retained** and **Revised**
present the same proposal and differ in the user's decision.

| Condition | What the user does | Target | Runtime key | Input field |
|---|---|---|---|---|
| Original | Continues describing the task | Original | `clean` | `shards` |
| Neutral | Asks two clarifying questions | Original | `neutral` | `conditions[0].neutral` |
| Retained | Proposes a change and rejects it | Original | `discussed` | `conditions[0].discussed` |
| Revised | Proposes the same change and accepts it | Revised | `revision` | `conditions[0].revision` |

The original reference is `answer`. The revised reference is `conditions[0].answer`.

### Single-turn controls

Each control covers the same 414 tasks. The files in `data/single/` contain
prompts. The evaluator looks up reference answers by task ID in the main dataset.

| Condition | User message | Input |
|---|---|---|
| Original | Original task stated directly | [dataset.json](data/evaluation/dataset.json) |
| Direct Revised | Revised task stated directly | [revised.json](data/single/revised.json) |
| Retained | Original task, proposal and rejection | [withdraw.json](data/single/withdraw.json) |
| Revised | Original task, proposal and acceptance | [accept.json](data/single/accept.json) |

### Findings

- **Rejected proposals still appear in answers.** Across ten models,
  we found 748 cases where a model answered correctly in Original and incorrectly
  in Retained. **446 (59.6%)** of those incorrect answers contained the rejected
  content. [Error analysis](https://arxiv.org/pdf/2610.06496v1#page=21)
- **Training on the active task helps.** Intent-OPSD improved mean multi-turn
  accuracy over the base checkpoint in **all 16 model–domain pairs** across four
  models and four domains. [Results by model and domain](https://junle-chen.github.io/intent-site/#results)

---

## 🧠 Training

### Intent-OPSD

The Student sees the full dialogue and samples an answer. The frozen Teacher
sees the original task for Original, Neutral and Retained, or the revised task
for Revised. At each step, both models predict the next token given the same
Student-generated prefix. Training minimizes their token-level Jensen–Shannon
divergence and updates only the Student's LoRA adapter.

<a href="https://junle-chen.github.io/intent-site/#method"><img src="Fig/intent-opsd.webp" alt="Intent-OPSD selects tasks the Teacher solves in both versions, matches each dialogue to the active task, and trains the Student on its own answer prefixes." width="100%" /></a>

[Intent-OPSD-Train](https://huggingface.co/datasets/Junle-cs/Intent-OPSD-Train)
contains **2,000 training candidates and 200 validation tasks** across four domains.
The [GitHub checkout](data/training/README.md) includes all validation files
and a [sample](data/training/code/train_sample.json) of the Code training pool.
For Code training, download the full 500-task file from the repository root.

```bash
hf download Junle-cs/Intent-OPSD-Train data/training/code/train.json \
  --repo-type dataset --local-dir .
```

**1. Prepare Teacher targets.** With the base model and User Simulator from
[Quick Start](#run-one-multi-turn-task) running, generate and verify targets for
the original and revised tasks. The launcher saves the Teacher bank under
`outputs/admission/`.

```bash
python scripts/intent_opsd.py admit --spec configs/experiments.json \
  --model Qwen3-8B --domain math --teacher-url http://127.0.0.1:8000
```

**2. Start the Student.** Stop the Teacher service to free GPU 0. Keep the
User Simulator running. The trainer computes Teacher predictions internally
with the adapter disabled.

```bash
python scripts/serve_model.py --spec configs/experiments.json \
  --role student --model Qwen3-8B --domain math --gpus 1 --port 8060
```

**3. Train and evaluate.** Keep the Student and User Simulator running until the
launcher finishes its initial check, training and paired Base/OPSD evaluation.

```bash
python scripts/intent_opsd.py run --spec configs/experiments.json \
  --model Qwen3-8B --domain math --train-gpus 0 \
  --user-port 8040 --assistant-port 8050 --student-port 8060
```

The run directory is `runs/qwen3-8b/math/`. Keep the Teacher bank, training
reports, Student histories and adapter checkpoints for matched SFT.

<details>
<summary><b>Other models and domains</b></summary>

The paper configurations use a Student service for Math, Database and all
Gemma runs. For the other Actions and Code runs, omit the Student service and
`--student-port`. Check the training GPU count in
[experiments.json](configs/experiments.json) for the chosen model and domain.

For Database, install the [Spider assets](data/spider/README.md) and start the
Teacher with a startup record.

```bash
python scripts/serve_model.py --spec configs/experiments.json \
  --role teacher --model Qwen3-8B --gpus 0 --port 8000 \
  --output-root runs/services/teacher
```

In another terminal on the same host, pass that record to admission.

```bash
python scripts/intent_opsd.py admit --spec configs/experiments.json \
  --model Qwen3-8B --domain database --teacher-url http://127.0.0.1:8000 \
  --teacher-provenance runs/services/teacher/provenance.json
```

</details>

### Matched SFT

The [matched SFT baseline](baseline/README.md) reuses the completed OPSD run's
Teacher targets and Student histories. Stop the manually started Student and
User Simulator first. Derive `matched_sft.json` from the saved OPSD configuration.

```bash
python scripts/intent_opsd.py sft-config --spec configs/experiments.json \
  --opsd-config-dir runs/qwen3-8b/math/configs --output-root runs/sft
```

Train the baseline using the generated configuration.

```bash
python scripts/run_matched_sft.py \
  --matrix runs/qwen3-8b/math/configs/matched_sft.json \
  --model Qwen3-8B --domain math --phase train --gpus 0
```

Evaluate the adapter. The launcher manages both the Assistant and User services.

```bash
python scripts/run_matched_sft.py \
  --matrix runs/qwen3-8b/math/configs/matched_sft.json \
  --model Qwen3-8B --domain math --phase evaluate \
  --assistant-gpu 0 --user-gpu 2 --assistant-port 8050 --user-port 8040
```

The launcher derives validation histories from saved OPSD records. The Gemma
configuration skips validation. The other three model configurations retain it.

---

## ⚙️ Configuration

[experiments.json](configs/experiments.json) extends [intent.json](configs/intent.json)
with the paper's model and domain settings. Nested objects merge, while lists and
scalar values replace inherited values. See the [configuration guide](configs/README.md)
for [vLLM memory and batching](configs/README.md#vllm-serving) and Teacher admission
checks.

To evaluate a new model, supply its endpoint, model ID and a fresh output
directory. To train one, extend `intent.json` with the model's `slug`, `model`,
`revision` and domain settings. Use the same spec for serving, admission and
training. Generate a new Teacher bank for each checkpoint.

<details>
<summary><b>Common arguments</b></summary>

| Argument | Usage |
|---|---|
| `--model` | Configuration key for serving and training (e.g. `Qwen3-8B`), served ID for evaluation (e.g. `Qwen/Qwen3-8B`). |
| `--spec` | Path to the experiment configuration. |
| `--mode` | `single`, `multi`, `accumulation` or `persistence`. |
| `--domain` / `--domains` | Train on one domain or evaluate one or more of `actions`, `code`, `database` and `math`. |
| `--limit` | Limit source tasks for multi-turn runs. Single-turn evaluation runs the selected domains in full. |
| `--workers` | Concurrent evaluation tasks, default 4. |
| `--role` | Serve a `teacher`, `student` or `user`. |
| `--gpus` / `--train-gpus` | GPU IDs such as `0` or `0,1`. Use `--train-gpus` for OPSD training. Multi-GPU serving uses tensor parallelism. |
| `--assistant-gpu` / `--user-gpu` | GPU IDs for matched SFT evaluation. |
| `--api-mode` / `--user-api-mode` | Request format for the Assistant or User Simulator. Choices are `vllm` (default), `openai` and `openai_reasoning`. |
| `--base-url` / `--user-base-url` / `--teacher-url` | Service roots without `/v1`. |
| `--port` | Port for the service being launched. |
| `--assistant-port` / `--user-port` / `--student-port` | Service ports used by the experiment launchers. |
| `--phase` | OPSD defaults to `all`. Matched SFT uses separate `train` and `evaluate` phases. |
| `--output-root` | Directory for evaluation results, SFT runs or service startup records, depending on the command. |
| `--opsd-config-dir` / `--matrix` | Saved OPSD configuration directory and the resulting matched SFT configuration file. |
| `--run-name` | Optional OPSD run group under `runs/`. |

Each launcher lists its full set of options with `--help`.

</details>

---

## 📁 Outputs

| Example run | Where to look |
|---|---|
| Multi-turn smoke test | `runs/smoke/math/multi/` contains `full.jsonl`, readable conversations in `logs/` and scores in `summary/`. |
| Single-turn evaluation | `runs/base/qwen3-8b/math/single/` contains a JSONL file and a `.summary.json` file per control. |
| Intent-OPSD | `runs/qwen3-8b/math/` contains configurations, training artifacts and evaluation results. |
| Matched SFT | `runs/sft/Qwen3-8B/math/` contains the paired baseline run. |

For both trained methods, open `evaluation/formal/summary.json` and
`evaluation/formal/vs_base.json` under the run directory for scores and paired
comparisons with Base.

## 🗂️ Repository Layout

| Path | Contents |
|---|---|
| [data/](data/README.md) | Benchmark inputs, training pools and external data setup |
| [scripts/](scripts/README.md) | Evaluation, serving and training commands |
| [configs/](configs/README.md) | Model revisions, protocol defaults and experiment settings |
| [src/](src/README.md) | Shared dialogue and model utilities |
| [src/evaluation/](src/evaluation/README.md) | Single-turn and multi-turn evaluation, summaries and comparisons |
| [src/opsd/](src/opsd/README.md) | Teacher admission, Student rollouts and distillation |
| [baseline/](baseline/README.md) | Matched SFT baseline |
| [tasks/](tasks/README.md) · [prompts/](prompts/README.md) | Domain verifiers and prompt templates |

---

## 🙏 Acknowledgements

We build on Microsoft's [Lost in Conversation](https://github.com/microsoft/lost_in_conversation)
and thank the authors for releasing their code and tasks.

## 📝 Citation

If you use Intent-Eval or Intent-OPSD, please cite [our paper](https://arxiv.org/abs/2610.06496).

```bibtex
@misc{chen2026changedmindmodeldidnt,
  title={You Changed Your Mind, The Model Didn't: Demystifying Intent in Multi-Turn Dialogue},
  author={Junle Chen and Wei Chen and Zhengjun Huang and Zhoujin Tian and Yuxuan Liu and Kai Wang and Rui Chen and Xiaofang Zhou},
  year={2026},
  eprint={2610.06496},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2610.06496},
}
```

## 📄 License

The code retains the upstream [MIT license](LICENSE) and Microsoft copyright notice.
See the [evaluation](https://huggingface.co/datasets/Junle-cs/Intent-Eval/blob/main/NOTICE.md)
and [training](https://huggingface.co/datasets/Junle-cs/Intent-OPSD-Train/blob/main/NOTICE.md)
data notices for source-specific terms.

<div align="center">

[Website](https://junle-chen.github.io/intent-site/) · [Paper](https://arxiv.org/abs/2610.06496) · [Data](data/README.md)

</div>
