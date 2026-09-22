# Domain tasks and verifiers

Each task adapter provides its prompt/output contract and answer scoring.
[__init__.py](__init__.py) lazily selects the adapter for a domain.

| File | Purpose |
|---|---|
| [actions/task_actions.py](actions/task_actions.py) | Tool-calling prompts, response parsing and Actions scoring interface. |
| [actions/eval_bfcl.py](actions/eval_bfcl.py) | BFCL-style function-name and argument matching. |
| [code/task_code.py](code/task_code.py) | Programming-task prompts, test loading and strict callable/interface checks. |
| [code/eval_code.py](code/eval_code.py) | Executes candidate programs against the task's test cases. |
| [database/task_database.py](database/task_database.py) | SQL task prompts and scoring interface. |
| [database/eval_spider_exec.py](database/eval_spider_exec.py) | Compares SQL execution results across the required database variants. |
| [database/eval_spider_parse.py](database/eval_spider_parse.py) | Parses SQL for the Spider evaluation helpers. |
| [math/task_math.py](math/task_math.py) | Math task prompts and numeric-answer scoring. |

Each domain's `__init__.py` is its package marker. Shared dialogue scoring calls
these adapters through [src/core.py](../src/core.py). Database evaluation needs
the external [Spider assets](../data/spider/README.md).
