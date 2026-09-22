# Implementation

| File or package | Purpose |
|---|---|
| [chat.py](chat.py) | Shared OpenAI-compatible model client, including generation requests, context-budget handling and retries. |
| [code_transforms.py](code_transforms.py) | Applies Code answer and callable-interface changes for scoring and single-turn controls. |
| [config.py](config.py) | Loads inherited experiment specifications and resolves runtime defaults. |
| [core.py](core.py) | Shared dialogue state, active-task scoring and response normalization. |
| [evaluation/](evaluation/README.md) | Runs dialogue/single-turn evaluation and summarizes or compares outputs. |
| [opsd/](opsd/README.md) | Implements OPSD training, Teacher admission, rollouts and the shared SFT trainer. |
| [__init__.py](__init__.py) | Python package marker. |

The public workflow is exposed through [scripts/](../scripts/README.md).

Shared dependencies outside this package are
[task_base.py](../task_base.py) (task interface),
[answer_sanitization.py](../answer_sanitization.py) (answer extraction),
[math_answer.py](../math_answer.py) (numeric answer parsing),
[artifact_digest.py](../artifact_digest.py) (content digests),
[util/io.py](../util/io.py) (JSON/JSONL and deterministic seed helpers), and
[utils.py](../utils.py) (conversation/console utilities).
